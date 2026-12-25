"""GPU/CPU adaptive DUAL-THRESHOLD peak finder -- the psana psalgos family (M. Dubrovin, SLAC/LCLS).

This is the *adaptive dual-threshold* cousin of peakfinder9: same adaptive LOCAL background (per-pixel mu/sigma
from a border ring, so no geometry/q needed), but instead of peakfinder9's 4-condition hierarchy it uses a
hysteresis dual threshold -- the region-growing idea behind psana's ``peak_finder_v4r3`` / droplet finders:

  * SEED  a peak where the local SNR clears the HIGH threshold (and the pixel is a local maximum),
  * GROW  it over connected pixels whose SNR clears the LOW threshold,
  * KEEP  components that contain a seed and whose integrated SNR (son = sum(I-bg)/sqrt(sum sigma^2)) and
    pixel count pass the cuts.

Everything reuses the peakfinder8/9 machinery: one fused CUDA kernel does the border-ring mu/sigma + local-max
+ the two thresholds in a single pass (snr, I-bg, sigma^2, grow-flag, seed-flag), then ndimage.label groups the
GROW pixels and the SAME gathered scatter-add reduction gives the per-peak stats. One code path runs on the GPU
(cupy) or CPU (numpy/scipy).

NOTE this is *modelled on* the Dubrovin/psalgos DUAL-THRESHOLD finder ``peaks_droplet`` = ``peak_finder_v4r3``
(a GPU re-implementation of the idea), not a port of the psalgos C++. Until 2026-10 this docstring said the two
agree on peaks. That rested on one comparison with the psana1-era ``psalgos`` package (July 2026): one
synthetic frame, psalgos ``peaks_droplet`` at absolute thresholds against this finder at SNR thresholds (neither
at GLINT's production setting), only this finder's peaks looked up in psalgos' list, and an earlier version of
this finder, before the GPU CCL (#51), abs_thr/sig_floor (#200) and masked-pixel (#231) changes. It cannot be
repeated today: the psana2 build ships ``peak_finder_v3r3_d2`` but not ``peak_finder_v4r3_d2`` (checked
2026-09-11), so psana2's own ``pypsalg.peaks_droplet_2d`` wrapper raises AttributeError. Agreement with
``peaks_droplet`` is therefore NOT verified. (The adaptive-SNR sibling ``peaks_adaptive`` = ``peak_finder_v3r3``
is in psana2; see peakfinder9.py.)
Credit: dual-threshold local-background peak finding -- M. Dubrovin (SLAC/LCLS), psalgos
(github.com/lcls-psana/psalgos), ``peak_finder_v4r3`` / ``peaks_droplet``; local-window lineage shared with
peakfinder9 (Gevorkov/CFEL). Authors of this GPU version: SLAC LCLS DRP team, with Claude (Anthropic).
"""
import os
import numpy as np

__all__ = ["peakfinder_v4", "PeakFinderV4", "PerPanelFinder", "merge_panel_peaks"]


def _xp(a):
    try:
        import cupy
        return cupy.get_array_module(a)
    except Exception:
        return np


def _ndimage(xp):
    if xp is np:
        import scipy.ndimage as ndi
    else:
        import cupyx.scipy.ndimage as ndi
    return ndi


def _scatter_max(xp, rows, values, n):
    out = xp.zeros(int(n))
    if xp is np:
        np.maximum.at(out, rows, values)
    else:
        import cupyx; cupyx.scatter_max(out, rows, values)
    return out


# Ring-accumulator precision. The ring carries only ~32 samples, so fp64 is far more precision than
# the statistic needs, and fp64 is half rate on A100 (and ~1/32-1/64 on fp32-strong cards) -- which
# matters because peakfind is the largest single stage of the device-resident pipeline.
#
# The variance is sq/nn - mbar*mbar with mbar the ACCUMULATOR-precision mean. It used to square `mu`, the
# mean already rounded to float, which costs ~2*mu*ulp(mu): ~12% of the variance at a 2000 ADU background with
# sigma 1, and at 8000 / sigma 1 it clamped 38% of rings to zero, so their pixels could never be peaks. The
# fp64 sums hid nothing; the rounding was after them (review 2026-12, test_peakfinder_mask.py part F).
#
# DO NOT simply change `double` to `float` here. The variance is sq/nn - mbar^2, a difference of two
# O(mu^2) quantities recovering an O(sigma^2) one; at a realistic pedestal (mu~2000 ADU, sigma~20)
# that burns ~4 of fp32's ~7 digits. MEASURED on an A100: a naive fp32 leaves `grow` bit-identical at
# 10 and 500 ADU but flips 1/3/5/7/16 pixels at 2000-8000 ADU, growing with pedestal and frame size --
# i.e. it would pass a synthetic low-background test and then silently perturb peak extents (and so
# centroids) on real detector data, while never looking broken (`seed` is unaffected, being far from
# its threshold).
#
# PFV4_FP32=1 selects the SHIFTED-DATA form instead: subtract a constant K taken from a valid ring
# sample before accumulating, so the sums carry O(sigma) rather than O(mu). Algebraically identical,
# and measured bit-identical to fp64 in `grow` AND `seed` at every pedestal (10/500/2000/8000 ADU) and
# size (1024/2048/4096 square) tested. 1.26x on the kernel; ~5% end-to-end, since the kernel is
# memory-bound (~80 loads/pixel) rather than fp64-ALU-bound -- the load count, not the precision, is
# the remaining lever. Default stays fp64 until it has run on real detector frames.
FP32_RING = os.environ.get("PFV4_FP32", "0") == "1"

# A pixel takes part in the ring, the local-max test and `valid` only if the mask keeps it AND its value
# is a finite number -- the kernel twin of PeakFinderV4._usable. Written as two comparisons rather than
# isfinite(): both are false for NaN and for +-inf, and the kernel needs no math header under NVRTC.
FINITE_MACRO = "#define GLINT_FINITE(v) ((v) <= 3.402823466e+38f && (v) >= -3.402823466e+38f)\n"


def _pfv4_source(fp32):
    """CUDA source of the fused stats kernel, ring accumulator in fp64 or (fp32=True) shifted fp32.
    Kept separate from the RawKernel so the arithmetic can be compiled and checked off a GPU
    (experiments/test_peakfinder_mask.py builds it as plain C++)."""
    # The ring weight g is 0 for a masked or non-finite pixel, and its value v is then 0 as well:
    # g*v with g=0 is NaN when v is NaN or inf, so in the fp64 form a masked NaN used to spoil every
    # ring it sat in (the shifted fp32 form already gated v on g>0).
    acc, val = (("float", "(g>0 ? (haveK ? I[j]-K : (K=I[j], haveK=1, 0.0f)) : 0.0f)") if fp32
                else ("double", "(g>0 ? (double)I[j] : 0.0)"))
    shift = "float K=0.0f; int haveK=0;" if fp32 else ""
    unshift = " + K" if fp32 else ""
    return FINITE_MACRO + r"""
        extern "C" __global__ void pfv4_stats(const float* I, const float* good, int H, int W, int r, int lmr,
            float thr_low, float thr_high, float min_sig, float abs_thr, float sig_floor,
            float* snr, float* sub, float* var, unsigned char* grow, unsigned char* seed){
          int idx = blockIdx.x*blockDim.x + threadIdx.x; if(idx >= H*W) return;
          int yy = idx / W, xx = idx % W; float Ic = I[idx];
          __ACC__ s=0, sq=0, nn=0;                            // border ring (Chebyshev distance == r)
          __SHIFT__
          for(int dy=-r; dy<=r; ++dy){
            int y=yy+dy; if(y<0||y>=H) continue;
            if(dy==-r || dy==r){
              for(int dx=-r; dx<=r; ++dx){ int x=xx+dx; if(x<0||x>=W) continue;
                int j=y*W+x; __ACC__ g=__G__, v=__VAL__; s+=g*v; sq+=g*v*v; nn+=g; }
            } else {
              int x=xx-r; if(x>=0){ int j=y*W+x; __ACC__ g=__G__, v=__VAL__; s+=g*v; sq+=g*v*v; nn+=g; }
              x=xx+r; if(x<W){ int j=y*W+x; __ACC__ g=__G__, v=__VAL__; s+=g*v; sq+=g*v*v; nn+=g; }
            }
          }
          __ACC__ mbar = nn>0.5 ? s/nn : 0;
          float mu = nn>0.5 ? (float)(mbar__UNSHIFT__) : 0.0f;
          float vv = nn>0.5 ? (float)(sq/nn - __MEAN_SQ__) : 0.0f; if(vv<0.0f) vv=0.0f;
          float sg = sqrtf(vv); int valid = (good[idx]>0.5f) && GLINT_FINITE(Ic) && (nn>0.5) && (sg>min_sig);
          float sgf = sg > sig_floor ? sg : sig_floor;                 // noise floor for the SNR denominator
          float sb = Ic - mu; float sn = valid ? sb/(sgf+1e-12f) : 0.0f;
          int islm = 1;                 // local max over the GOOD, finite pixels of the (2*lmr+1) neighbourhood
          for(int dy=-lmr; dy<=lmr && islm; ++dy){ int y=yy+dy; if(y<0||y>=H) continue;
            for(int dx=-lmr; dx<=lmr; ++dx){ int x=xx+dx; if(x<0||x>=W) continue;
              int j=y*W+x; if(good[j]>0.5f && GLINT_FINITE(I[j]) && I[j] > Ic){ islm=0; break; } } }
          snr[idx]=sn; sub[idx]= (valid && sb>0.0f)? sb:0.0f; var[idx]=vv;   // finite wherever I is not
          grow[idx] = (valid && sn > thr_low) ? 1 : 0;
          seed[idx] = (valid && sn > thr_high && islm && sb > abs_thr) ? 1 : 0;
        }""".replace("__ACC__", acc).replace("__G__", "(GLINT_FINITE(I[j]) ? good[j] : 0.0f)") \
            .replace("__VAL__", val).replace("__SHIFT__", shift).replace("__UNSHIFT__", unshift) \
            .replace("__MEAN_SQ__", "mbar*mbar")


_PFV4 = {}
def _pfv4_kernel(fp32=None):
    """One fused fp32 kernel: per pixel, border-ring mu/sigma + (2lmr+1) local-max, then the two SNR
    thresholds -> snr, (I-bg), sigma^2, grow-flag (snr>thr_low), seed-flag (snr>thr_high & local max).

    `fp32` (default: the PFV4_FP32 env knob) switches the ring accumulator to the shifted fp32 form."""
    fp32 = FP32_RING if fp32 is None else bool(fp32)
    if fp32 not in _PFV4:
        import cupy
        _PFV4[fp32] = cupy.RawKernel(_pfv4_source(fp32), "pfv4_stats")
    return _PFV4[fp32]


_REDUCE = None
def _reduce_kernel():
    """One pass over the label image, replacing nonzero + 5 bincount + scatter_max + 5 gathers.

    The eager chain walked the same `rows` six times, each pass its own kernel, after compacting the
    label image with nonzero() and gathering sub/var/seed/yy/xx through it. This does all of it in a
    single pass: ~99% of pixels read their 4-byte label and leave, only the survivors do atomics.

    Two things fall out of working per pixel rather than per compacted row. The centroid coordinates
    are just idx/W and idx%W, so the two full-frame float64 mgrid arrays -- 134 MB EACH at 4096^2 --
    are neither gathered nor allocated. And sub/var/seed are read at their natural index, so those
    gathers disappear as well.

    Measured bit-identical to the bincount chain (every find() field, exactly zero deviation) and
    reproducible run to run, even though atomics fix no summation order. That is not luck: `sub` and
    `var` are float32, hence exact in float64, and idx/W is a small integer, so every accumuland is
    exact and each label's sum needs ~24 + log2(max npix) + the intensity dynamic range in bits, well
    inside float64's 53. Order-independence follows from exactness. It would stop holding for a peak
    whose partial sums span more than ~2^29 in magnitude, which max_pix=200 makes unreachable here."""
    global _REDUCE
    if _REDUCE is None:
        import cupy
        _REDUCE = cupy.RawKernel(r"""
        extern "C" __global__ void pfv4_reduce(const int* lab, const float* sub, const float* var,
            const unsigned char* seed, int H, int W,
            double* mass, double* sumvar, double* cyn, double* cxn, int* npix, unsigned char* hasseed){
          int idx = blockIdx.x*blockDim.x + threadIdx.x; if(idx >= H*W) return;
          int L = lab[idx]; if(L == 0) return;        // the ~99% leave here, having read 4 bytes
          int rr = L - 1;
          double iv = (double)sub[idx];
          atomicAdd(&mass[rr], iv);
          atomicAdd(&sumvar[rr], (double)var[idx]);
          atomicAdd(&cyn[rr], iv * (double)(idx / W));
          atomicAdd(&cxn[rr], iv * (double)(idx % W));
          atomicAdd(&npix[rr], 1);
          if(seed[idx]) hasseed[rr] = 1;              // racing writers all store the same 1
        }""", "pfv4_reduce")
    return _REDUCE


_CCL = None
def _ccl_module():
    """Sync-free 4-connectivity connected-components labeling (atomic union-find, Playne-Komura).

    Replaces ndi.label(grow) + the int(n) per-frame D2H sync + the ``if n == 0`` host branch. Five
    fixed-schedule kernels over grid=(HW+255)//256, blk=256 (data-independent launch => no host
    readback of the component count anywhere on the hot path):

      K1 init    : par[p] = p if grow[p] else -1                 (self-root; -1 = background)
      K2 merge   : unite right (p+1) and down (p+W) ONLY         (4-CONN -- NO diagonal p+W+-1)
      K3 flatten : par[p] = findr(par,p)                          (every fg pixel -> its root)
      K4 claim   : root pixels take a DENSE id via one global atomicAdd(counter) -> lab[root]=1..K
      K5 write   : lab[p] = grow[p] ? lab[par[p]] : 0            (0=bg, dense 1..K -> feeds pfv4_reduce)

    Dense labels are 1..K int32 exactly (0=bg), so pfv4_reduce's rr=L-1 indexes the size-C reduce
    arrays in range. Overflow (K > C) is flagged in overflow[0] and the pixel dropped (lab=0); the
    flag is read ONCE at end of run, never per frame. Dense numbering is atomic-order nondeterministic
    run-to-run -- CORRECT: the invariant is the PARTITION, not the numbering (the oracle sort neutralizes it)."""
    global _CCL
    if _CCL is None:
        import cupy
        _CCL = cupy.RawModule(code=r"""
        extern "C" {

        // read-only find: NO writes -> safe under concurrent merge. Terminates because union-by-min
        // keeps every edge pointing to a strictly smaller id (par[non-root] < id), so p decreases each hop.
        __device__ int ccl_find_ro(const int* par, int p){ while(par[p]!=p) p=par[p]; return p; }

        __device__ void ccl_unite(int* par, int a, int b){    // textbook Komura union-by-min, read-only find
          while(true){ a=ccl_find_ro(par,a); b=ccl_find_ro(par,b); if(a==b) return;
            int hi=a>b?a:b, lo=a<b?a:b;
            if(atomicCAS(&par[hi],hi,lo)==hi) return; } }      // attach larger root under smaller; spin on failure

        __global__ void ccl_init(const unsigned char* grow, int* par, int N){
          int p = blockIdx.x*blockDim.x + threadIdx.x; if(p>=N) return;
          par[p] = grow[p] ? p : -1; }

        __global__ void ccl_merge(const unsigned char* grow, int* par, int H, int W){
          int p = blockIdx.x*blockDim.x + threadIdx.x; int N=H*W; if(p>=N || !grow[p]) return;
          int y=p/W, x=p%W;
          if(x+1<W && grow[p+1]) ccl_unite(par,p,p+1);         // right
          if(y+1<H && grow[p+W]) ccl_unite(par,p,p+W); }       // down  (4-CONN: right+down only)

        // flatten: read-only find, then write ONLY this pixel's own par[p]. Write targets are disjoint
        // across threads (each writes par[p_orig]) => no clobbering. (A compressing find that writes
        // par of OTHER pixels races here: a neighbour's path-halving overwrites this pixel's finalized
        // root with a non-root intermediate, and flatten has no retry loop to repair it.)
        __global__ void ccl_flatten(const unsigned char* grow, int* par, int N){
          int p = blockIdx.x*blockDim.x + threadIdx.x; if(p>=N || !grow[p]) return;
          par[p] = ccl_find_ro(par,p); }

        __global__ void ccl_claim(const unsigned char* grow, const int* par, int* lab,
            int* counter, int* overflow, int N, int C){
          int p = blockIdx.x*blockDim.x + threadIdx.x; if(p>=N || !grow[p]) return;
          if(par[p]==p){                                       // roots only
            int d = atomicAdd(counter,1) + 1;                  // dense id 1..K
            if(d > C){ atomicExch(overflow,1); lab[p]=0; }     // overflow: drop + flag (no per-frame read)
            else lab[p]=d; } }                                 // stash dense id AT the root pixel

        __global__ void ccl_write(const unsigned char* grow, const int* par, int* lab, int N){
          int p = blockIdx.x*blockDim.x + threadIdx.x; if(p>=N) return;
          lab[p] = grow[p] ? lab[par[p]] : 0; }                // 0=bg, dense 1..K -> pfv4_reduce unchanged

        }
        """, options=("--std=c++11",))
    return _CCL


class PeakFinderV4:
    """Adaptive dual-threshold peak finder (psana psalgos family). No geometry/q -- only the image shape (+ mask).

    Parameters (nearest psalgos ``peaks_droplet`` = ``peak_finder_v4r3`` names in brackets; psalgos' thresholds
    are absolute detector units, these are SNRs unless stated):
      window_radius     [r0/dr]        radius of the local-background ring.
      thr_low           [thr_low]      SNR to GROW a peak (a pixel joins if snr > thr_low).
      thr_high          [thr_high]     SNR to SEED a peak (a component is kept only if it contains snr > thr_high).
      son_min           [-]            the integrated peak SNR sum(I-bg)/sqrt(sum sigma^2) must exceed this
                                       (v4r3 has no such cut; ``peaks_adaptive``'s son_min is the analogue).
      min_pix, max_pix  [npix_min/npix_max]
      min_sig, local_max_radius, dtype.
      abs_thr           [-]            a seed pixel must also rise abs_thr detector units above the local
                                       background -- peakfinder8's --threshold, applied to (I - bg) rather than
                                       to the raw pixel (identical where the background is ~0). Default 0: off.
      sig_floor         [-]            floor on the local sigma inside the SNR only (I-bg)/max(sigma, sig_floor), so
                                       a zero-clamped background cannot inflate the SNR. Default 0: off.
    """

    def __init__(self, mask=None, *, shape=None, window_radius=4, thr_low=5.0, thr_high=8.0, son_min=8.0,
                 min_sig=0.0, local_max_radius=1, min_pix=1, max_pix=200, dtype=None,
                 abs_thr=0.0, sig_floor=0.0):
        if mask is not None:
            xp = _xp(mask); good = mask.astype(bool)
        elif shape is not None:
            xp = np; good = np.ones(shape, bool)
        else:
            raise ValueError("pass either mask (2-D bool) or shape=(H, W)")
        self._xp = xp; self._ndi = _ndimage(xp)
        self.dt = xp.float64 if dtype is None else dtype
        self.good = good; self._goodf = good.astype(self.dt)
        self.H, self.W = good.shape
        self.r = int(window_radius)
        self.p = dict(thr_low=thr_low, thr_high=thr_high, son_min=son_min, min_sig=min_sig,
                      local_max_radius=int(local_max_radius), min_pix=min_pix, max_pix=max_pix,
                      abs_thr=float(abs_thr), sig_floor=float(sig_floor))
        self._fused_gpu = False
        # Stage-1 sync-free CCL: env selects the default path; find(..., _force_ccl=) overrides per call
        # (mandatory for single-process A/B on the SAME finder + frame). C = fixed reduce capacity.
        self._use_ccl = os.environ.get("GLINT_PF_CCL") == "1"
        self._ccl_C = 65536
        if xp is not np and self.dt == xp.float32:
            npix = self.H * self.W
            self._pfv4 = _pfv4_kernel(); self._blk = 256; self._grid = (npix + 255) // 256
            self._reduce = _reduce_kernel()
            self._goodf_flat = xp.ascontiguousarray(self._goodf.ravel())
            self._snr = xp.empty(npix, xp.float32); self._sub = xp.empty(npix, xp.float32)
            self._var = xp.empty(npix, xp.float32)
            self._grow = xp.empty(npix, xp.uint8); self._seed = xp.empty(npix, xp.uint8)
            self._fused_gpu = True
            # CCL device state (all device-resident; nothing here is read back on the hot path)
            mod = _ccl_module()
            self._ccl_init = mod.get_function("ccl_init")
            self._ccl_merge = mod.get_function("ccl_merge")
            self._ccl_flatten = mod.get_function("ccl_flatten")
            self._ccl_claim = mod.get_function("ccl_claim")
            self._ccl_write = mod.get_function("ccl_write")
            self._ccl_par = xp.empty(npix, xp.int32)
            self._ccl_lab = xp.empty(npix, xp.int32)
            self._ccl_counter = xp.zeros(1, xp.int32)
            self._ccl_overflow = xp.zeros(1, xp.int32)   # reset once here; read once at end of run
        # Only the eager reduction gathers centroids through coordinate arrays; the fused kernel
        # derives them from the pixel index. Two float64 frames is 268 MB at 4096^2, so do not
        # allocate them where nothing reads them.
        if not self._fused_gpu:
            self.yy, self.xx = (g.astype(xp.float64) for g in xp.mgrid[0:self.H, 0:self.W])

    def _usable(self, I):
        """Per-frame usable pixels: the mask keeps them AND their value is finite. A NaN or inf pixel is
        treated as a bad pixel whatever the mask says -- it cannot be a background sample, a local-max
        competitor or a peak pixel. On a finite frame this is exactly `self.good`."""
        return self.good & self._xp.isfinite(I)

    def _ring_bg(self, I, good=None):
        """Portable adaptive local mu/sigma from the border ring (box-filter differences), CPU/fp64 path.
        `good` is the frame's usable-pixel mask (default ``_usable(I)``)."""
        xp = self._xp; ndi = self._ndi; r = self.r
        g = self._usable(I) if good is None else good
        goodf = g.astype(self.dt)
        w, wi = 2 * r + 1, 2 * r - 1
        bs = lambda a, s: ndi.uniform_filter(a, size=s, mode="constant") * float(s * s)
        # Bad pixels are ZEROED with where(), never multiplied by a 0.0 weight: NaN*0 and inf*0 are NaN,
        # and uniform_filter's running sum carries one NaN to the rest of its row and then, in the second
        # separable pass, down every later row -- one masked NaN blanked the frame below and to the right
        # of it. Bit-identical to the old `I * goodf` / `(I * goodf) * I` on a finite frame.
        Ig = xp.where(g, I, 0.0); Ig2 = xp.where(g, I * I, 0.0)
        ring_sum = bs(Ig, w) - bs(Ig, wi); ring_sq = bs(Ig2, w) - bs(Ig2, wi)
        ring_n = bs(goodf, w) - bs(goodf, wi); nz = ring_n > 0.5
        den = xp.where(nz, ring_n, 1.0); mu = ring_sum / den
        sig = xp.sqrt(xp.clip(ring_sq / den - mu * mu, 0.0, None))
        return mu, sig, nz

    def _stats(self, I):
        """-> snr, sub(=clip(I-bg)), var(=sigma^2), grow (dual-thresh low), seed (dual-thresh high + local max).

        Masked and non-finite pixels take no part in any of it: not the ring, not `valid`, and not the
        local-max test -- a masked hot pixel next to a peak used to stop every pixel of the peak from
        being a local maximum, so the peak had no seed and was dropped. The fused kernel does the same."""
        xp = self._xp; ndi = self._ndi; p = self.p; H, W = self.H, self.W
        if self._fused_gpu:
            Ic = xp.ascontiguousarray(I.ravel(), dtype=xp.float32)
            self._pfv4((self._grid,), (self._blk,),
                       (Ic, self._goodf_flat, np.int32(H), np.int32(W), np.int32(self.r),
                        np.int32(p["local_max_radius"]), np.float32(p["thr_low"]), np.float32(p["thr_high"]),
                        np.float32(p["min_sig"]), np.float32(p["abs_thr"]), np.float32(p["sig_floor"]),
                        self._snr, self._sub, self._var, self._grow, self._seed))
            return (self._snr.reshape(H, W), self._sub.reshape(H, W), self._var.reshape(H, W),
                    self._grow.reshape(H, W), self._seed.reshape(H, W))
        g = self._usable(I)
        mu, sig, nz = self._ring_bg(I, g); sub = I - mu
        valid = g & nz & (sig > p["min_sig"])
        sgf = xp.maximum(sig, p["sig_floor"]) if p["sig_floor"] > 0 else sig
        snr = xp.where(valid, sub / (sgf + 1e-12), 0.0)
        lm = 2 * p["local_max_radius"] + 1
        islm = I >= ndi.maximum_filter(xp.where(g, I, -xp.inf), size=lm)
        grow = valid & (snr > p["thr_low"])
        seed = valid & (snr > p["thr_high"]) & islm
        if p["abs_thr"] > 0:
            seed = seed & (sub > p["abs_thr"])
        return snr, xp.where(valid, xp.clip(sub, 0.0, None), 0.0), sig * sig, grow, seed

    def find(self, image, _force_ccl=None):
        xp = self._xp; ndi = self._ndi; H, W = self.H, self.W; p = self.p
        I = image.astype(self.dt)
        snr, sub, var, grow, seed = self._stats(I)
        use_ccl = self._use_ccl if _force_ccl is None else _force_ccl
        if self._fused_gpu and use_ccl:
            # --- Stage-1 SYNC-FREE PATH: GPU CCL at fixed capacity C, no host readback of the count ---
            N = H * W; C = self._ccl_C
            grow_flat = grow.ravel()                               # C-contiguous view of self._grow (no copy)
            par = self._ccl_par; lab = self._ccl_lab
            self._ccl_counter[...] = 0                             # device fill on compute stream (no host stall)
            self._ccl_init((self._grid,), (self._blk,), (grow_flat, par, np.int32(N)))
            self._ccl_merge((self._grid,), (self._blk,), (grow_flat, par, np.int32(H), np.int32(W)))
            self._ccl_flatten((self._grid,), (self._blk,), (grow_flat, par, np.int32(N)))
            self._ccl_claim((self._grid,), (self._blk,),
                            (grow_flat, par, lab, self._ccl_counter, self._ccl_overflow,
                             np.int32(N), np.int32(C)))
            self._ccl_write((self._grid,), (self._blk,), (grow_flat, par, lab, np.int32(N)))
            mass = xp.zeros(C, xp.float64); sumvar = xp.zeros(C, xp.float64)
            cyn = xp.zeros(C, xp.float64);  cxn = xp.zeros(C, xp.float64)
            npix_i = xp.zeros(C, xp.int32); hs = xp.zeros(C, xp.uint8)
            self._reduce((self._grid,), (self._blk,),
                         (lab, sub.ravel(), var.ravel(), seed.ravel(), np.int32(H), np.int32(W),
                          mass, sumvar, cyn, cxn, npix_i, hs))            # lab already int32 -> no cast/copy
            npix = npix_i.astype(xp.float64)
            cm = xp.clip(mass, 1e-12, None)
            cy, cx = cyn / cm, cxn / cm
            has_seed = hs
            son = mass / xp.sqrt(xp.clip(sumvar, 1e-12, None))
            sel = (has_seed > 0) & (npix >= p["min_pix"]) & (npix <= p["max_pix"]) & (son > p["son_min"])
            return {"x": cx[sel], "y": cy[sel], "intensity": mass[sel], "snr": son[sel],
                    "npix": npix[sel].astype(xp.int64)}
        lbl, n = ndi.label(grow)                                    # connected regions above the LOW threshold
        if n == 0:
            z = xp.zeros(0)
            return {"x": z, "y": z, "intensity": z, "snr": z, "npix": z.astype(xp.int64)}
        n = int(n)
        if self._fused_gpu:
            mass = xp.zeros(n, xp.float64); sumvar = xp.zeros(n, xp.float64)
            cyn = xp.zeros(n, xp.float64);  cxn = xp.zeros(n, xp.float64)
            npix_i = xp.zeros(n, xp.int32); hs = xp.zeros(n, xp.uint8)
            self._reduce((self._grid,), (self._blk,),
                         (xp.ascontiguousarray(lbl.ravel(), dtype=xp.int32),
                          sub.ravel(), var.ravel(), seed.ravel(), np.int32(H), np.int32(W),
                          mass, sumvar, cyn, cxn, npix_i, hs))
            npix = npix_i.astype(xp.float64)
            cm = xp.clip(mass, 1e-12, None)
            cy, cx = cyn / cm, cxn / cm
            has_seed = hs
        else:
            lab = lbl.ravel(); pix = xp.nonzero(lab)[0]; rows = lab[pix] - 1
            iv = sub.ravel()[pix]
            mass = xp.bincount(rows, weights=iv, minlength=n)
            sumvar = xp.bincount(rows, weights=var.ravel()[pix], minlength=n)
            npix = xp.bincount(rows, minlength=n).astype(xp.float64)
            cm = xp.clip(mass, 1e-12, None)
            cy = xp.bincount(rows, weights=iv * self.yy.ravel()[pix], minlength=n) / cm
            cx = xp.bincount(rows, weights=iv * self.xx.ravel()[pix], minlength=n) / cm
            has_seed = _scatter_max(xp, rows, seed.ravel()[pix].astype(xp.float64), n)  # HIGH-thresh hysteresis
        son = mass / xp.sqrt(xp.clip(sumvar, 1e-12, None))          # integrated peak SNR
        sel = (has_seed > 0) & (npix >= p["min_pix"]) & (npix <= p["max_pix"]) & (son > p["son_min"])
        return {"x": cx[sel], "y": cy[sel], "intensity": mass[sel], "snr": son[sel],
                "npix": npix[sel].astype(xp.int64)}

    def find_stream(self, frames):
        """Batch of host frames with the H2D transfer hidden behind compute (pinned + double-buffer)."""
        xp = self._xp
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        N, H, W = frames.shape
        if xp is np:
            return [self.find(frames[i]) for i in range(N)]
        import cupy
        dt = self.dt
        hp = cupy.cuda.alloc_pinned_memory(N * H * W * xp.dtype(dt).itemsize)
        host = np.frombuffer(hp, dt, N * H * W).reshape(N, H, W); host[:] = frames
        cs = cupy.cuda.Stream(non_blocking=True); comp = cupy.cuda.get_current_stream()
        gbuf = [cupy.empty((H, W), dt), cupy.empty((H, W), dt)]; ev = [cupy.cuda.Event(), cupy.cuda.Event()]
        with cs:
            gbuf[0].set(host[0]); ev[0].record(cs)
        out = []
        for i in range(N):
            s = i % 2
            if i + 1 < N:
                with cs:
                    gbuf[(i + 1) % 2].set(host[i + 1]); ev[(i + 1) % 2].record(cs)
            comp.wait_event(ev[s]); out.append(self.find(gbuf[s]))
        return out


def peakfinder_v4(image, mask=None, **kw):
    """One-shot: build a PeakFinderV4 from the image shape/mask and find peaks in one frame."""
    if mask is None:
        mask = (image == image)
    return PeakFinderV4(mask, **kw).find(image)


def merge_panel_peaks(peaks, rects):
    """Concatenate per-panel peak dicts into one, in data-array coordinates: each panel's x (fs) is
    shifted by its rect's fs0 and y (ss) by its ss0. `rects` are half-open (ss0, ss1, fs0, fs1)."""
    xp = _xp(peaks[0]["x"])
    out = {"x": xp.concatenate([pk["x"] + rc[2] for pk, rc in zip(peaks, rects)]),
           "y": xp.concatenate([pk["y"] + rc[0] for pk, rc in zip(peaks, rects)])}
    for k in ("intensity", "snr", "npix"):
        out[k] = xp.concatenate([pk[k] for pk in peaks])
    return out


class PerPanelFinder:
    """One local peak finder per detector panel of a panel-stacked data array, called as one finder.

    A CrystFEL geometry lays its panels out as rectangles of one 2-D slab, and two panels that touch
    in the ARRAY are in general not neighbours in the lab. A single v4/pf9 finder over the slab does not
    know where a panel ends: its background ring, its local-max window and its connected-component
    labelling all reach into the next panel's rows. Where the two panels' backgrounds differ, the
    mixed ring inflates sigma and peaks within ~window_radius of the seam are lost; two spots on
    either side of an unmasked seam merge into one peak with a centroid between them. Masking a
    1-px panel border does not help, since the ring reaches r=4 px.

    This runs one finder on each panel's own rectangle and shifts its peaks back into array
    coordinates -- what experiments/xtc_bridge/xtc_core._PanelFinders does on the xtc route, and what
    CrystFEL does per panel. Build it with one finder per rect, each on that rect's mask:

        PerPanelFinder([PeakFinderV4(mask[a:b, c:d], **kw) for (a, b, c, d) in rects], rects, mask.shape)

    `r`, `dt` and `p` are the first panel finder's, so code that reports the finder's settings still can.
    """

    def __init__(self, finders, rects, shape):
        self.finders = list(finders)
        self.rects = [tuple(int(v) for v in rc) for rc in rects]
        if len(self.finders) != len(self.rects) or not self.finders:
            raise ValueError("PerPanelFinder needs one finder per rect")
        self.H, self.W = int(shape[0]), int(shape[1])
        for k in ("r", "dt", "p", "_xp"):
            if hasattr(self.finders[0], k):
                setattr(self, k, getattr(self.finders[0], k))

    def find(self, image):
        return merge_panel_peaks([f.find(image[a:b, c:d])
                                  for f, (a, b, c, d) in zip(self.finders, self.rects)], self.rects)
