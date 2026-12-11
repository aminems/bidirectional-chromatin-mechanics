#!/usr/bin/env python3
"""
Step 3: Official GTDB Release 226 (ar53_r226.tree) Phylogeny Pruning & PGLS Suite
  1. Parses the official GTDB r226 archaeal 53-marker concatenated ML tree (6,968 species reps).
  2. Maps all 59 Archaea in Paper 16 to their exact GTDB r226 ar53 species representative leaves
     (plus deduplicated n=58 unique-species tree excluding duplicate L. ossiferum strain B-36).
  3. Extracts exact root-to-MRCA phylogenetic VCV matrix V_GTDB and patristic distance matrix D_GTDB
     using the official GTDB archaeal tree topology and branch lengths.
  4. Fits exact Pagel's lambda ML PGLS and OU+nugget ML PGLS across:
     - Official Pfam HMMER3 (--cut_ga) predictors: log(1+n_hist_pfam), 1[n_hist_pfam >= 2],
       log(1+n_hist_domains_pfam), and binary Bulk_Wrap
     - Responses: WS10%, synonymous dWS10, and wobble pos3_ws10
     - Controlling for Hyperthermophily and GC%
  5. Also runs GTDB ar53 PGLS directly on Hocher et al. (2022) experimental proteomics (n=14)!
"""

import json
import os
import re
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_pgls import fit_pgls
from upgrade_pgls_k2p import fit_pgls_ou


def resolve_data(*parts):
    """Locate a data/metadata file inside ROOT/data, ROOT/metadata, or parent workspace data/."""
    for base in (
        os.path.join(ROOT, "data"),
        os.path.join(ROOT, "metadata"),
        os.path.join(os.path.dirname(ROOT), "data"),
    ):
        cand = os.path.join(base, *parts)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, "data", *parts)


def resolve_manifest_path(p):
    """Resolve paths recorded in master_manifest.json across monorepo and standalone layouts."""
    if not p:
        return None
    if os.path.isabs(p) and os.path.exists(p):
        return p
    rel = p[len("paper16/"):] if p.startswith("paper16/") else p
    for base in (ROOT, os.path.dirname(ROOT)):
        for sub in (rel, p):
            cand = os.path.join(base, sub)
            if os.path.exists(cand):
                return cand
    bn = os.path.basename(p)
    for sub in ("data/fasta", "data/ft", "data/genomes"):
        cand = os.path.join(ROOT, sub, bn)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, rel)


class Node:
    __slots__ = ("name", "length", "children", "parent", "depth")
    def __init__(self, name="", length=0.0):
        self.name = name
        self.length = length
        self.children = []
        self.parent = None
        self.depth = 0.0


def parse_newick(s):
    """Fast iterative Newick parser handling quoted labels, internal support labels, and branch lengths."""
    s = s.strip()
    if s.endswith(";"):
        s = s[:-1]
    root = Node("ROOT", 0.0)
    cur = root
    i = 0
    n = len(s)

    def read_token(idx):
        if idx < n and s[idx] in ("'", '"'):
            q = s[idx]
            idx += 1
            start = idx
            while idx < n and s[idx] != q:
                idx += 1
            tok = s[start:idx]
            return tok, idx + 1
        start = idx
        while idx < n and s[idx] not in "(),:;":
            idx += 1
        return s[start:idx].strip(), idx

    while i < n:
        ch = s[i]
        if ch == "(":
            child = Node()
            child.parent = cur
            cur.children.append(child)
            cur = child
            i += 1
        elif ch == ",":
            parent = cur.parent
            sib = Node()
            sib.parent = parent
            parent.children.append(sib)
            cur = sib
            i += 1
        elif ch == ")":
            cur = cur.parent
            i += 1
        elif ch == ":":
            i += 1
            val, i = read_token(i)
            try:
                cur.length = max(0.0, float(val))
            except ValueError:
                cur.length = 0.0
        elif ch in " \t\r\n":
            i += 1
        else:
            tok, i = read_token(i)
            cur.name = tok
    return root


def index_leaves_and_depths(root):
    """Compute exact root-to-node depths and return leaf dict name -> Node."""
    leaves = {}
    stack = [(root, 0.0)]
    while stack:
        nd, d = stack.pop()
        nd.depth = d
        if not nd.children:
            if nd.name:
                leaves[nd.name] = nd
        else:
            for ch in nd.children:
                stack.append((ch, d + ch.length))
    return leaves


def compute_vcv_and_patristic(leaf_nodes):
    """Compute exact root-to-MRCA VCV matrix V and patristic distance matrix D for a list of leaf Nodes."""
    n = len(leaf_nodes)
    # Build ancestor chain with depths for each leaf
    anc_maps = []
    for nd in leaf_nodes:
        am = {}
        cur = nd
        while cur is not None:
            am[id(cur)] = cur.depth
            cur = cur.parent
        anc_maps.append(am)

    V = np.zeros((n, n), dtype=np.float64)
    D = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        hi = leaf_nodes[i].depth
        V[i, i] = hi
        ami = anc_maps[i]
        for j in range(i + 1, n):
            hj = leaf_nodes[j].depth
            # Walk up from leaf j until hitting an ancestor of i
            cur = leaf_nodes[j]
            while cur is not None and id(cur) not in ami:
                cur = cur.parent
            h_mrca = cur.depth if cur is not None else 0.0
            V[i, j] = V[j, i] = h_mrca
            dij = max(0.0, hi + hj - 2.0 * h_mrca)
            D[i, j] = D[j, i] = dij
    scale = float(np.mean(np.diag(V)))
    return V / max(scale, 1e-12), D / max(scale, 1e-12)


# Verified manual GTDB r226 ar53 leaf overrides for Asgard MAGs & renamed taxa
EXPLICIT_GTDB_MAP = {
    "asg_prometheo": "RS_GCF_008000775.2",  # Prometheoarchaeum syntrophicum MK-D1
    "asg_loki":      "GB_GCA_025839675.1",  # Lokiarchaeum ossiferum B-35
    "asg_loki2":     "GB_GCA_025839675.1",  # Lokiarchaeum ossiferum B-36 (same species; deduplicated in n=58)
    "asg_heimdall":  "GB_GCA_021513715.1",  # Heimdallarchaeum endolithica (c__Heimdallarchaeia)
    "asg_nyl":       "GB_GCA_018238545.1",  # Heimdallarchaeaceae UBA460 (c__Heimdallarchaeia)
    "asg_hod":       "GB_GCA_011364965.1",  # Hodarchaeum (o__Hodarchaeales)
    "asg_thor":      "GB_GCA_018238375.1",  # Thorarchaeia WTCK01 (c__Thorarchaeia)
    "asg_odin":      "GB_GCA_001940665.2",  # Odinarchaeum yellowstonii (c__Odinarchaeia)
}


def map_archaea_to_gtdb(arch_df, manifest, leaves):
    sp_to_leaf, gen_to_leaf = {}, {}
    tax_of = {}
    with open(resolve_data("gtdb", "ar53_taxonomy_r226.tsv")) as f:
        for ln in f:
            acc, tax = ln.strip().split("\t")
            if acc in leaves:
                tax_of[acc] = tax
                parts = dict(p.split("__", 1) for p in tax.split(";") if "__" in p)
                sp = parts.get("s", "").lower()
                gen = parts.get("g", "").lower()
                if sp:
                    sp_to_leaf.setdefault(sp, []).append(acc)
                if gen:
                    gen_to_leaf.setdefault(gen, []).append(acc)

    mapped = []
    for _, row in arch_df.iterrows():
        gid = row["id"]
        if gid in EXPLICIT_GTDB_MAP and EXPLICIT_GTDB_MAP[gid] in leaves:
            acc = EXPLICIT_GTDB_MAP[gid]
            mapped.append((gid, acc, "explicit", tax_of.get(acc, "")))
            continue
        fa = resolve_manifest_path(manifest[gid]["fasta"])
        hdr = open(fa).readline().strip().lower()
        hit, mode = None, None
        for sp, accs in sp_to_leaf.items():
            if sp and sp in hdr:
                hit, mode = accs[0], "species"
                break
        if not hit:
            toks = [w.strip(",;[]") for w in hdr.split()[1:] if w not in ("candidatus", "archaeon", "mag:")]
            for w in toks[:3]:
                if w in gen_to_leaf:
                    hit, mode = gen_to_leaf[w][0], "genus"
                    break
        if hit:
            mapped.append((gid, hit, mode, tax_of.get(hit, "")))
        else:
            print(f"  [UNMAPPED] {gid} ({row['label']}): {hdr[:90]}")
    return pd.DataFrame(mapped, columns=["id", "gtdb_leaf", "match_mode", "gtdb_taxonomy"])


def main():
    print("Parsing official GTDB r226 ar53_r226.tree...")
    tree_txt = open(resolve_data("gtdb", "ar53_r226.tree")).read()
    root = parse_newick(tree_txt)
    leaves = index_leaves_and_depths(root)
    print(f"Parsed GTDB ar53_r226 tree: {len(leaves)} species-representative leaves.")

    manifest = {m["id"]: m for m in json.load(open(resolve_data("master_manifest.json")))}
    mm = pd.read_csv(os.path.join(RESULTS_DIR, "master_metrics.csv"))
    pf = pd.read_csv(os.path.join(RESULTS_DIR, "pfam_hmmer_summary.csv"))
    old = pd.read_csv(os.path.join(RESULTS_DIR, "mechanistic_histone_cai.csv"))

    arch = mm[mm["domain"] == "Archaea"].merge(
        pf[["id", "n_hist_pfam", "n_hist_domains_pfam", "his_cai_pct_pfam", "n_alba_pfam"]], on="id", how="left"
    ).merge(old[["id", "n_histfold"]], on="id", how="left")

    map_df = map_archaea_to_gtdb(arch, manifest, leaves)
    map_df.to_csv(os.path.join(RESULTS_DIR, "archaea_gtdb_r226_mapping.csv"), index=False)
    print(f"Mapped {len(map_df)}/{len(arch)} Archaea to GTDB r226 ar53 leaves "
          f"({(map_df['match_mode']=='species').sum()} exact species, {(map_df['match_mode']=='explicit').sum()} explicit Asgard, "
          f"{(map_df['match_mode']=='genus').sum()} genus).")

    # Run on unique GTDB species (deduplicating identical leaves like L. ossiferum B-35/B-36)
    sub_all = arch.merge(map_df, on="id", how="inner")
    sub_uniq = sub_all.drop_duplicates(subset=["gtdb_leaf"], keep="first").reset_index(drop=True)
    print(f"Unique GTDB ar53 tips for strict PGLS: n = {len(sub_uniq)} (from {len(sub_all)} total Archaea)")

    leaf_nodes = [leaves[acc] for acc in sub_uniq["gtdb_leaf"]]
    V_gtdb, D_gtdb = compute_vcv_and_patristic(leaf_nodes)

    # Save pruned GTDB distance matrix
    pd.DataFrame(D_gtdb, index=sub_uniq["id"], columns=sub_uniq["id"]).round(5).to_csv(
        os.path.join(RESULTS_DIR, "archaea_gtdb_r226_patristic_dist.csv")
    )

    is_hyper = (sub_uniq["temp"] == "Hyper").astype(float).to_numpy()
    gc = sub_uniq["gc_pct"].to_numpy()
    bulk_wrap = sub_uniq["clade"].isin(["Asgard", "Eury-H+", "Eury-Dbl"]).astype(float).to_numpy()
    log_pfam = np.log1p(sub_uniq["n_hist_pfam"].fillna(0).to_numpy())
    ge2_pfam = (sub_uniq["n_hist_pfam"].fillna(0) >= 2).astype(float).to_numpy()
    log_dom = np.log1p(sub_uniq["n_hist_domains_pfam"].fillna(0).to_numpy())
    log_old = np.log1p(sub_uniq["n_histfold"].fillna(0).to_numpy())
    ge2_old = (sub_uniq["n_histfold"].fillna(0) >= 2).astype(float).to_numpy()

    out = {"n_total_mapped": len(sub_all), "n_unique_tips": len(sub_uniq), "models": {}}

    for pred_name, pred_vec in [
        ("log1p_n_hist_pfam", log_pfam),
        ("ge2_n_hist_pfam", ge2_pfam),
        ("log1p_n_dom_pfam", log_dom),
        ("log1p_n_hist_old", log_old),
        ("ge2_n_hist_old", ge2_old),
        ("bulk_wrap", bulk_wrap),
    ]:
        X = np.column_stack([np.ones(len(sub_uniq)), pred_vec, is_hyper, gc])
        out["models"][pred_name] = {}
        print("\n" + "=" * 96)
        print(f"OFFICIAL GTDB r226 ar53 PGLS (n={len(sub_uniq)} unique species): y ~ 1 + {pred_name} + Hyper + GC%")
        print("=" * 96)
        for targ in ["ws_10", "dWS10", "pos3_ws10"]:
            y = sub_uniq[targ].to_numpy()
            r_ols = fit_pgls(y, X, V_gtdb, lam=0.0)
            r_lam = fit_pgls(y, X, V_gtdb, lam=None)
            r_ou  = fit_pgls_ou(y, X, D_gtdb)
            out["models"][pred_name][targ] = {"ols": r_ols, "gtdb_pagel_ml": r_lam, "gtdb_ou_ml": r_ou}
            print(f"  {targ:<9} | OLS      : beta={r_ols['beta'][1]:+6.2f} t={r_ols['t'][1]:+5.2f} p={r_ols['p'][1]:.2e} | Hyper p={r_ols['p'][2]:.2f} | GC p={r_ols['p'][3]:.2f}")
            print(f"  {targ:<9} | Pagel-ML (lam={r_lam['lambda']:.3f}): beta={r_lam['beta'][1]:+6.2f} t={r_lam['t'][1]:+5.2f} p={r_lam['p'][1]:.2e} | Hyper p={r_lam['p'][2]:.2f} | GC p={r_lam['p'][3]:.2f}")
            print(f"  {targ:<9} | OU+error (alp={r_ou['alpha']:.2f}): beta={r_ou['beta'][1]:+6.2f} t={r_ou['t'][1]:+5.2f} p={r_ou['p'][1]:.2e} | Hyper p={r_ou['p'][2]:.2f} | GC p={r_ou['p'][3]:.2f}")

    # Also run official GTDB ar53 PGLS on Hocher et al. (2022) proteomics (n=14 with OGT)!
    hp = pd.read_csv(os.path.join(RESULTS_DIR, "hocher2022_experimental_validation.csv"))
    hp_m = hp.merge(map_df, on="id", how="inner")
    hp_m = hp_m[hp_m["OGT_C"].notna()].drop_duplicates(subset=["gtdb_leaf"]).reset_index(drop=True)
    Vh, Dh = compute_vcv_and_patristic([leaves[acc] for acc in hp_m["gtdb_leaf"]])
    Xh = np.column_stack([np.ones(len(hp_m)), hp_m["log_Histone_MS"].to_numpy(), hp_m["OGT_C"].to_numpy(), hp_m["gc_pct"].to_numpy()])
    out["hocher_gtdb_pgls"] = {"n": len(hp_m)}
    print("\n" + "=" * 96)
    print(f"OFFICIAL GTDB r226 ar53 PGLS ON HOCHER 2022 PROTEOMICS (n={len(hp_m)}): y ~ log10(Hist_MS) + OGT + GC%")
    print("=" * 96)
    for targ in ["ws_10", "dWS10"]:
        y = hp_m[targ].to_numpy()
        r_lam = fit_pgls(y, Xh, Vh, lam=None)
        r_ou = fit_pgls_ou(y, Xh, Dh)
        out["hocher_gtdb_pgls"][targ] = {"gtdb_pagel_ml": r_lam, "gtdb_ou_ml": r_ou}
        print(f"  {targ:<6} | Pagel-ML (lam={r_lam['lambda']:.3f}): Hist beta={r_lam['beta'][1]:+5.2f} t={r_lam['t'][1]:+5.2f} p={r_lam['p'][1]:.2e} | OGT p={r_lam['p'][2]:.2f} | GC p={r_lam['p'][3]:.2f}")
        print(f"  {targ:<6} | OU+error (alp={r_ou['alpha']:.2f}): Hist beta={r_ou['beta'][1]:+5.2f} t={r_ou['t'][1]:+5.2f} p={r_ou['p'][1]:.2e} | OGT p={r_ou['p'][2]:.2f} | GC p={r_ou['p'][3]:.2f}")

    out_json = os.path.join(RESULTS_DIR, "pgls_gtdb_r226.json")
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()
