#!/usr/bin/env python3
"""
Core multichannel quaternion cross-spectral library for Paper 16.

Implements Paper 3's two-FFT quaternion spectrum decomposition:
  z1 = u_A + i*u_T,  z2 = u_G + i*u_C
transformed into the exact full-rank 3-mode chemical basis:
  WS = (u_A + u_T) - (u_G + u_C)   [RC-even: DNA bending / chromatin]
  RY = (u_A + u_G) - (u_T + u_C)   [RC-odd:  purine/pyrimidine stacking / alpha-helix]
  KM = (u_T + u_G) - (u_A + u_C)   [RC-odd:  keto/amino]

Includes:
  - Repeat-window-trimmed Welch cross-spectral density estimation
  - Exact analytical GC-stratified Markov-1 (dinucleotide) null PSD
  - Flanking-continuum normalization & helical peak/band metrics
  - Per-gene amino-acid-preserving synonymous codon shuffle
  - Codon-position-resolved (pos1, pos2, pos3) WS helical periodicity
  - Pure intergenic DNA helical autocorrelation excess over Markov-1
"""

import numpy as np

# ASCII -> 0(A), 1(T), 2(G), 3(C), 4(other/N)
LUT = np.full(256, 4, dtype=np.uint8)
LUT[ord("A")] = LUT[ord("a")] = 0
LUT[ord("T")] = LUT[ord("t")] = 1
LUT[ord("G")] = LUT[ord("g")] = 2
LUT[ord("C")] = LUT[ord("c")] = 3

COMP = np.array([1, 0, 3, 2, 4], dtype=np.uint8)

# 4-channel {A,T,G,C} -> 3 orthogonal chemical contrasts {WS, RY, KM}
C_CHEM = np.array([
    [ 1.0,  1.0, -1.0, -1.0],  # WS (RC-even)
    [ 1.0, -1.0,  1.0, -1.0],  # RY (RC-odd)
    [-1.0,  1.0,  1.0, -1.0],  # KM (RC-odd)
], dtype=np.float64)

# Genetic Code Table 11 (Bacterial/Archaeal/Plant Plastid; identical to Standard for CDS shuffling)
CODON_TABLE_11 = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S","AGT":"S","AGC":"S",
    "CCT":"P","CCC":"P","CCA":"P","CCG":"P","ACT":"T","ACC":"T","ACA":"T","ACG":"T",
    "GCT":"A","GCC":"A","GCA":"A","GCG":"A","TAT":"Y","TAC":"Y","TAA":"*","TAG":"*",
    "TGA":"*","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q","AAT":"N","AAC":"N",
    "AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E","TGT":"C","TGC":"C",
    "TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R","AGA":"R","AGG":"R",
    "GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}
B2I = {"A": 0, "T": 1, "G": 2, "C": 3}
AAS = sorted(set(CODON_TABLE_11.values()))
AA2ID = {a: i for i, a in enumerate(AAS)}
STOP_ID = AA2ID["*"]
CODON2AA = np.zeros(64, dtype=np.int32)
for _cod, _aa in CODON_TABLE_11.items():
    CODON2AA[B2I[_cod[0]] * 16 + B2I[_cod[1]] * 4 + B2I[_cod[2]]] = AA2ID[_aa]


def read_fasta_records(path, max_bp=25_000_000):
    """Read FASTA into dict of seq_id -> uint8 array (0..4)."""
    records = {}
    cur_id = None
    chunks = []
    total = 0
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                if cur_id is not None and chunks:
                    records[cur_id] = np.concatenate(chunks)
                cur_id = line[1:].split()[0].decode("ascii", errors="ignore")
                chunks = []
                if total >= max_bp:
                    cur_id = None
                    break
            elif cur_id is not None:
                raw = np.frombuffer(line.strip(), dtype=np.uint8)
                enc = LUT[raw]
                chunks.append(enc)
                total += len(enc)
                if total >= max_bp:
                    break
        if cur_id is not None and chunks:
            records[cur_id] = np.concatenate(chunks)
    return records


def exact_markov1_psd_stratified(dinuc_weight_list, ks, W):
    """Exact analytical 4x4 Hermitian Markov-1 PSD averaged across GC strata."""
    nfreq = len(ks)
    zs = np.exp(-2j * np.pi * ks / W)
    I4 = np.eye(4, dtype=np.complex128)
    S_acc = np.zeros((nfreq, 4, 4), dtype=np.complex128)
    tot_w = 0
    for dinuc, weight in dinuc_weight_list:
        if weight <= 0:
            continue
        row_sums = dinuc.sum(axis=1, keepdims=True)
        if np.any(row_sums == 0):
            continue
        T = dinuc / row_sums
        vals, vecs = np.linalg.eig(T.T)
        pi_stat = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        pi_stat = np.maximum(pi_stat, 1e-12)
        pi_stat /= np.sum(pi_stat)
        R0 = np.diag(pi_stat) - np.outer(pi_stat, pi_stat)
        A = T - np.outer(np.ones(4), pi_stat)
        D_pi = np.diag(pi_stat)
        S_loc = np.empty((nfreq, 4, 4), dtype=np.complex128)
        for idx, z in enumerate(zs):
            M = D_pi @ (A * z) @ np.linalg.inv(I4 - A * z)
            S_loc[idx] = R0 + M + M.conj().T
        S_acc += weight * S_loc
        tot_w += weight
    return S_acc / max(tot_w, 1)


def compute_clean_welch(seq_list, W=2048, hop=512, gc_bins=10, spike_thresh=15.0):
    """
    Compute repeat-trimmed Welch 4x4 Hermitian cross-spectral matrix S_emp[k, 4, 4]
    on P in [7.0, 16.5] bp via Paper 3's two-FFT quaternion decomposition, plus
    exact GC-stratified analytical Markov-1 null S_m1[k, 4, 4].
    """
    win = np.hanning(W).astype(np.float64)
    win /= np.sqrt(np.sum(win ** 2))

    k_lo_all = int(np.floor(W / 16.5))
    k_hi_all = int(np.ceil(W / 7.0))
    ks = np.arange(k_lo_all, k_hi_all + 1)
    k_neg = (-ks) % W

    k_chk_lo = int(W / 25.0)
    k_chk_hi = int(W / 4.0)

    S_acc = np.zeros((len(ks), 4, 4), dtype=np.complex128)
    dinuc_by_gc = [np.zeros((4, 4), dtype=np.int64) for _ in range(gc_bins)]
    w_by_gc = [0] * gc_bins
    n_total = 0
    n_kept = 0
    gc_sum = 0.0

    for seq in seq_list:
        L = len(seq)
        if L < W:
            continue
        starts = np.arange(0, L - W + 1, hop)
        is_n = (seq >= 4).astype(np.int32)
        cs = np.concatenate(([0], np.cumsum(is_n)))
        valid_starts = starts[(cs[starts + W] - cs[starts]) == 0]
        if len(valid_starts) == 0:
            continue

        bs = 512
        for i0 in range(0, len(valid_starts), bs):
            b_starts = valid_starts[i0:i0 + bs]
            idx = b_starts[:, None] + np.arange(W)[None, :]
            segs = seq[idx]
            n_total += segs.shape[0]

            uA = (segs == 0).astype(np.float64) * win[None, :]
            uT = (segs == 1).astype(np.float64) * win[None, :]
            uG = (segs == 2).astype(np.float64) * win[None, :]
            uC = (segs == 3).astype(np.float64) * win[None, :]

            # Paper 3 Two-FFT decomposition
            Z1 = np.fft.fft(uA + 1j * uT, axis=1)
            Z2 = np.fft.fft(uG + 1j * uC, axis=1)

            # Spectral repeat-window outlier filter
            P_chk = (np.abs(Z1[:, k_chk_lo:k_chk_hi]) ** 2 +
                     np.abs(Z2[:, k_chk_lo:k_chk_hi]) ** 2)
            med_p = np.median(P_chk, axis=1)
            max_p = np.max(P_chk, axis=1)
            keep = (med_p > 0) & ((max_p / np.maximum(med_p, 1e-12)) < spike_thresh)
            if not np.any(keep):
                continue

            segs_k = segs[keep]
            Z1_k = Z1[keep]
            Z2_k = Z2[keep]
            Bk = segs_k.shape[0]
            n_kept += Bk

            gc_w = np.mean((segs_k == 2) | (segs_k == 3), axis=1)
            gc_sum += float(np.sum(gc_w))
            bins = np.clip((gc_w * gc_bins).astype(np.int32), 0, gc_bins - 1)
            pairs = segs_k[:, :-1] * 4 + segs_k[:, 1:]
            for b_id in np.unique(bins):
                m = bins == b_id
                dinuc_by_gc[b_id] += np.bincount(pairs[m].ravel(), minlength=16).reshape(4, 4)
                w_by_gc[b_id] += int(np.sum(m))

            UA = 0.5 * (Z1_k[:, ks] + np.conj(Z1_k[:, k_neg]))
            UT = -0.5j * (Z1_k[:, ks] - np.conj(Z1_k[:, k_neg]))
            UG = 0.5 * (Z2_k[:, ks] + np.conj(Z2_k[:, k_neg]))
            UC = -0.5j * (Z2_k[:, ks] - np.conj(Z2_k[:, k_neg]))

            U = np.stack([UA, UT, UG, UC], axis=-1)
            S_acc += np.einsum("bfi,bfj->fij", U, np.conj(U))

    S_emp = S_acc / max(n_kept, 1)
    S_m1 = exact_markov1_psd_stratified(list(zip(dinuc_by_gc, w_by_gc)), ks, W)
    gc_mean = 100.0 * gc_sum / max(n_kept, 1)
    return ks, S_emp, S_m1, n_kept, n_total, gc_mean


def analyze_helical_band(ks, S_emp, S_m1, W=2048):
    """Extract WS/RY/KM helical peaks, sub-band averages, signed d_rho, and curves."""
    periods = W / ks
    S_c = np.einsum("ai,fij,bj->fab", C_CHEM, S_emp, C_CHEM)
    S_c_m1 = np.einsum("ai,fij,bj->fab", C_CHEM, S_m1, C_CHEM)

    flank = ((periods >= 7.2) & (periods <= 8.8)) | ((periods >= 12.8) & (periods <= 16.0))
    hel = (periods >= 9.4) & (periods <= 12.0)

    def excess_over_flank(emp_vec, m1_vec):
        ratio = np.real(emp_vec) / np.real(m1_vec)
        coef = np.polyfit(ks[flank], ratio[flank], 1)
        baseline = np.polyval(coef, ks)
        diff = ratio - baseline
        flank_std = np.std(ratio[flank] - baseline[flank])
        return ratio, ratio / baseline, diff / max(flank_std, 1e-9)

    raw_WS, r_WS, z_WS = excess_over_flank(S_c[:, 0, 0], S_c_m1[:, 0, 0])
    raw_RY, r_RY, z_RY = excess_over_flank(S_c[:, 1, 1], S_c_m1[:, 1, 1])
    raw_KM, r_KM, z_KM = excess_over_flank(S_c[:, 2, 2], S_c_m1[:, 2, 2])

    kernel = np.array([0.25, 0.5, 0.25])
    r_WS_sm = np.convolve(r_WS, kernel, mode="same")
    r_RY_sm = np.convolve(r_RY, kernel, mode="same")
    r_KM_sm = np.convolve(r_KM, kernel, mode="same")

    hel_idx = np.where(hel)[0]
    i_ws = hel_idx[int(np.argmax(r_WS_sm[hel_idx]))]
    i_ry = hel_idx[int(np.argmax(r_RY_sm[hel_idx]))]
    i_km = hel_idx[int(np.argmax(r_KM_sm[hel_idx]))]

    def signed_rho_bump(a, b, idx_peak):
        rho = np.real(S_emp[:, a, b]) / np.sqrt(np.real(S_emp[:, a, a]) * np.real(S_emp[:, b, b]))
        coef = np.polyfit(ks[flank], rho[flank], 1)
        base = np.polyval(coef, ks)
        return float(np.mean((rho - base)[idx_peak - 1:idx_peak + 2]))

    m_10 = (periods >= 9.8) & (periods <= 10.6)
    m_11 = (periods >= 10.8) & (periods <= 11.6)

    peaks = {"WS": r_WS_sm[i_ws] - 1.0, "RY": r_RY_sm[i_ry] - 1.0, "KM": r_KM_sm[i_km] - 1.0}
    dom_mode = max(peaks, key=peaks.get)

    # Binned curves (8.5 to 12.5 bp in 0.25 bp bins) for plotting
    edges = np.arange(8.5, 12.75, 0.25)
    ws_curve = [float(np.mean(raw_WS[(periods >= edges[i]) & (periods < edges[i + 1])])) for i in range(len(edges) - 1)]
    ry_curve = [float(np.mean(raw_RY[(periods >= edges[i]) & (periods < edges[i + 1])])) for i in range(len(edges) - 1)]

    return {
        "P_ws": float(periods[i_ws]),
        "ws_pct": float(100.0 * (r_WS_sm[i_ws] - 1.0)),
        "z_ws": float(z_WS[i_ws]),
        "P_ry": float(periods[i_ry]),
        "ry_pct": float(100.0 * (r_RY_sm[i_ry] - 1.0)),
        "z_ry": float(z_RY[i_ry]),
        "km_pct": float(100.0 * (r_KM_sm[i_km] - 1.0)),
        "ws_10": float(100.0 * (np.mean(r_WS[m_10]) - 1.0)),
        "ws_11": float(100.0 * (np.mean(r_WS[m_11]) - 1.0)),
        "ry_10": float(100.0 * (np.mean(r_RY[m_10]) - 1.0)),
        "ry_11": float(100.0 * (np.mean(r_RY[m_11]) - 1.0)),
        "dAT": signed_rho_bump(0, 1, i_ws),
        "dGC": signed_rho_bump(2, 3, i_ws),
        "dAG": signed_rho_bump(0, 2, i_ry),
        "dom": dom_mode,
        "ws_curve": ws_curve,
        "ry_curve": ry_curve,
    }


def parse_ft_features(ft_path):
    """
    Parse NCBI feature table (.ft) ->
      cds_by_acc: dict[acc] -> list of (start0, end0, strand)
      rrna16s:    list of (acc, start0, end0, strand, product)
    """
    cds_by_acc = {}
    rrna16s = []
    cur_acc = None
    cur_feat = None
    cur_coords = None

    with open(ft_path, "r") as f:
        for line in f:
            if line.startswith(">Feature"):
                parts = line.strip().split()
                # Header looks like: >Feature ref|NC_005791.1| or >Feature gb|CP042905.2|
                tok = parts[1] if len(parts) > 1 else ""
                if "|" in tok:
                    segs = [x for x in tok.split("|") if x]
                    cur_acc = segs[1] if len(segs) >= 2 else segs[0]
                else:
                    cur_acc = tok
                cds_by_acc.setdefault(cur_acc, [])
                cur_feat = None
                continue
            if not line.strip():
                continue
            if not line.startswith("\t"):
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    feat = parts[2]
                    s_str = parts[0].lstrip("<>")
                    e_str = parts[1].lstrip("<>")
                    try:
                        s, e = int(s_str), int(e_str)
                    except ValueError:
                        cur_feat = None
                        continue
                    strand = +1 if s < e else -1
                    s0, e0 = (s - 1, e) if s < e else (e - 1, s)
                    cur_feat = feat
                    cur_coords = (cur_acc, s0, e0, strand)
                    if feat == "CDS" and cur_acc is not None:
                        cds_by_acc[cur_acc].append((s0, e0, strand))
                else:
                    # Multi-exon continuation -> mark previous as multi-exon if needed
                    pass
            else:
                # Qualifier line
                if cur_feat == "rRNA" and cur_coords is not None:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2 and parts[0] == "product":
                        prod = parts[1]
                        if "16S" in prod or "small subunit" in prod.lower():
                            rrna16s.append((*cur_coords, prod))
    return cds_by_acc, rrna16s


def parse_gff_cds(gff_path):
    cds_by_acc = {}
    with open(gff_path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split("\t")
            if len(p) >= 7 and p[2] == "CDS":
                cds_by_acc.setdefault(p[0], []).append(
                    (int(p[3]) - 1, int(p[4]), +1 if p[6] == "+" else -1)
                )
    return cds_by_acc


def synonymous_shuffle_genome(seq, cds_list, rng):
    """Per-gene amino-acid-preserving synonymous codon permutation."""
    out = seq.copy()
    mask = np.zeros(len(seq), dtype=bool)
    n_shuf = 0
    for s, e, strand in cds_list:
        if s < 0 or e > len(seq) or (e - s) < 90 or (e - s) % 3 != 0:
            continue
        sub = seq[s:e]
        if np.any(sub >= 4):
            continue
        mask[s:e] = True
        if strand == -1:
            sub = COMP[sub[::-1]]
        codons = sub.reshape(-1, 3)
        c_idx = codons[:, 0].astype(np.int32) * 16 + codons[:, 1].astype(np.int32) * 4 + codons[:, 2].astype(np.int32)
        aa_ids = CODON2AA[c_idx]
        if np.any(aa_ids[:-1] == STOP_ID):
            continue
        shuf_codons = codons.copy()
        for aa in np.unique(aa_ids[:-1]):
            pos = np.where(aa_ids[:-1] == aa)[0]
            if len(pos) > 1:
                shuf_codons[pos] = codons[rng.permutation(pos)]
        flat = shuf_codons.ravel()
        if strand == -1:
            flat = COMP[flat[::-1]]
        out[s:e] = flat
        n_shuf += 1
    return out, mask, n_shuf


def codon_position_ws_helical(seq, cds_list, W_cod=256, hop_cod=128):
    """
    Codon-position-resolved WS helical analysis (pos1, pos2, pos3 separately!).
    Each position sequence has 1 base per codon, so DNA period P_bp corresponds
    to codon period P_cod = P_bp / 3 (e.g., 10.1 bp <-> 3.37 codons!).
    Returns WS10% (in P_bp in [9.8, 10.6] -> P_cod in [3.27, 3.53]) and WS11%
    ([10.8, 11.6] -> [3.60, 3.87]) relative to smooth flanking codon continuum
    (P_bp in [7.2, 8.8] U [12.8, 16.0] bp) for pos1, pos2, and pos3!
    """
    win = np.hanning(W_cod).astype(np.float64)
    win /= np.sqrt(np.sum(win ** 2))
    nfreq = W_cod // 2 + 1
    ks = np.arange(1, nfreq)  # exclude DC
    P_bp = 3.0 * W_cod / ks   # period in base pairs!

    flank = ((P_bp >= 7.2) & (P_bp <= 8.8)) | ((P_bp >= 12.8) & (P_bp <= 16.0))
    m_10 = (P_bp >= 9.8) & (P_bp <= 10.6)
    m_11 = (P_bp >= 10.8) & (P_bp <= 11.6)

    psd = np.zeros((3, len(ks)), dtype=np.float64)
    n_win = 0

    for s, e, strand in cds_list:
        if s < 0 or e > len(seq) or (e - s) < W_cod * 3 or (e - s) % 3 != 0:
            continue
        sub = seq[s:e]
        if np.any(sub >= 4):
            continue
        if strand == -1:
            sub = COMP[sub[::-1]]
        codons = sub.reshape(-1, 3)  # (N_cod, 3)
        nc = codons.shape[0]
        for st in range(0, nc - W_cod + 1, hop_cod):
            blk = codons[st:st + W_cod]  # (W_cod, 3)
            ws = np.where((blk == 0) | (blk == 1), 1.0, -1.0)  # (W_cod, 3)
            ws -= np.mean(ws, axis=0, keepdims=True)
            F = np.fft.rfft(ws * win[:, None], axis=0)  # (nfreq, 3)
            P_w = np.abs(F[1:, :]) ** 2  # (len(ks), 3)
            psd += P_w.T
            n_win += 1

    if n_win < 20:
        return None, n_win

    psd /= n_win
    out = {}
    for pos_i, nm in enumerate(["pos1", "pos2", "pos3"]):
        vec = psd[pos_i]
        # Linear baseline fit on flanking frequencies
        coef = np.polyfit(ks[flank], vec[flank], 1)
        base = np.polyval(coef, ks)
        ratio = vec / np.maximum(base, 1e-12)
        out[f"{nm}_ws10"] = float(100.0 * (np.mean(ratio[m_10]) - 1.0))
        out[f"{nm}_ws11"] = float(100.0 * (np.mean(ratio[m_11]) - 1.0))
    return out, n_win


def intergenic_ws_autocorr(seq, mask, max_lag=16):
    """WS autocorrelation excess over Markov-1 on pure intergenic segments >= 80 bp."""
    non_cds = ~mask
    diff = np.diff(np.concatenate(([0], non_cds.astype(np.int8), [0])))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    segs = [seq[s:e] for s, e in zip(starts, ends) if (e - s) >= 80 and not np.any(seq[s:e] >= 4)]
    tot_bp = sum(len(x) for x in segs)
    if tot_bp < 20_000:
        return None, tot_bp

    dinuc = np.zeros((4, 4), dtype=np.int64)
    num = np.zeros(max_lag + 1)
    cnt = np.zeros(max_lag + 1)
    w_all = np.concatenate([np.where((x == 0) | (x == 1), 1.0, -1.0) for x in segs])
    mu = float(np.mean(w_all))
    var = float(np.var(w_all))
    for x in segs:
        pairs = x[:-1] * 4 + x[1:]
        dinuc += np.bincount(pairs, minlength=16).reshape(4, 4)
        w = np.where((x == 0) | (x == 1), 1.0, -1.0) - mu
        L = len(w)
        for lag in range(1, min(max_lag + 1, L)):
            num[lag] += float(np.dot(w[:-lag], w[lag:]))
            cnt[lag] += (L - lag)
    r_emp = (num[1:] / np.maximum(cnt[1:], 1)) / max(var, 1e-12)

    T = dinuc / np.maximum(dinuc.sum(axis=1, keepdims=True), 1)
    vals, vecs = np.linalg.eig(T.T)
    pi = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
    pi = np.maximum(pi, 1e-12)
    pi /= np.sum(pi)
    c_ws = np.array([1.0, 1.0, -1.0, -1.0])
    c0 = c_ws - np.dot(pi, c_ws)
    v0 = float(np.dot(pi, c0 ** 2))
    r_m1 = np.zeros(max_lag)
    Tm = np.eye(4)
    for lag in range(1, max_lag + 1):
        Tm = Tm @ T
        r_m1[lag - 1] = float(np.dot(pi * c0, Tm @ c0)) / v0
    diff_r = r_emp - r_m1
    hel_ac = 0.5 * (diff_r[9] + diff_r[10]) - 0.5 * (diff_r[4] + diff_r[5])
    return {"dR10": float(diff_r[9]), "dR11": float(diff_r[10]), "dR5": float(diff_r[4]), "hel_ac": float(hel_ac)}, tot_bp
