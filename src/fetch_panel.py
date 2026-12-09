#!/usr/bin/env python3
"""
Stage 1: Assemble the ~90-genome Paper 16 Master Panel (FASTA + NCBI .ft feature tables).
Reuses all already-downloaded files in data/ and downloads ONLY new genomes and missing .ft files
into paper16/data/{fasta,ft}/. Writes paper16/data/master_manifest.json.
"""

import json
import os
import time
import urllib.parse
import urllib.request

FASTA_DIR = "paper16/data/fasta"
FT_DIR = "paper16/data/ft"
os.makedirs(FASTA_DIR, exist_ok=True)
os.makedirs(FT_DIR, exist_ok=True)
HEADERS = {"User-Agent": "SpectralGenomicsPaper16/1.0"}


def get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def efetch_text(acc, rettype="fasta"):
    url = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
           f"db=nuccore&id={urllib.parse.quote(acc)}&rettype={rettype}&retmode=text")
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def esearch_top_chrom(term, min_slen=200_000, max_slen=15_000_000, retmax=8):
    q = urllib.parse.quote(term)
    url = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
           f"db=nuccore&term={q}&retmax={retmax}&sort=SLEN&retmode=json")
    data = get_json(url)
    ids = data.get("esearchresult", {}).get("idlist", [])
    time.sleep(0.35)
    if not ids:
        return []
    sum_url = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
               f"db=nuccore&id={','.join(ids)}&retmode=json")
    sdata = get_json(sum_url).get("result", {})
    time.sleep(0.35)
    out = []
    for uid in ids:
        rec = sdata.get(uid)
        if not rec:
            continue
        title = rec.get("title", "")
        slen = int(rec.get("slen", 0))
        if "plasmid" in title.lower():
            continue
        if min_slen <= slen <= max_slen:
            out.append({"acc": rec.get("accessionversion", ""), "title": title, "slen": slen})
    return out


def first_acc_from_fasta(fpath):
    with open(fpath, "rb") as f:
        line = f.readline().decode("ascii", errors="ignore").strip()
    if line.startswith(">"):
        return line[1:].split()[0]
    return None


# ==============================================================================
# 1. ALREADY-LOCAL ARCHAEA (we just ensure every one has a .ft file too!)
# (id, label, clade, his_class, temp, existing_fasta, existing_ft_or_None)
# his_class: "Wrap" (bulk histone wrapping), "NoWrap" (no histones / HTa / repurposed / TACK-Alba), "Thaum" (separate sensitivity check!)
# ==============================================================================
EXISTING_ARCHAEA = [
    ("asg_prometheo",  "P. syntrophicum",    "Asgard",      "Asg", "Meso",  "data/chromatin_genomes/asgard_prometheoarchaeum.fasta",      "data/chromatin_gff/asgard_prometheoarchaeum.ft"),
    ("asg_loki",       "L. ossiferum",       "Asgard",      "Asg", "Meso",  "data/chromatin_genomes/asgard_lokiarchaeum.fasta",           "data/chromatin_gff/asgard_lokiarchaeum.ft"),
    ("asg_heimdall",   "Heimdallarchaeia",   "Asgard",      "Asg", "Meso",  "data/chromatin_genomes_step3/asgard_heimdall.fasta",         "data/chromatin_gff/asgard_heimdall.ft"),
    ("asg_hod",        "Hodarchaeales",      "Asgard",      "Asg", "Meso",  "data/chromatin_genomes_step3/asgard_hodarchaeales.fasta",    "data/chromatin_gff/asgard_hodarchaeales.ft"),
    ("eury_mmarip",    "M. maripaludis",     "Eury-H+",     "Yes", "Meso",  "data/chromatin_genomes/arch_mmaripaludis.fasta",             "data/chromatin_gff/arch_mmaripaludis.ft"),
    ("eury_macet",     "M. acetivorans",     "Eury-H+",     "Yes", "Meso",  "data/chromatin_genomes/arch_macetivorans.fasta",             None),
    ("eury_mhung",     "M. hungatei",        "Eury-H+",     "Yes", "Meso",  "data/chromatin_genomes_step3/arch_mhungatei.fasta",          None),
    ("eury_msmith",    "M. smithii",         "Eury-H+",     "Yes", "Meso",  "data/chromatin_genomes_step3/arch_msmithii.fasta",           None),
    ("eury_mtherm",    "M. thermautotroph.", "Eury-H+",     "Yes", "Therm", "data/chromatin_genomes/arch_mthermautotrophicus.fasta",      None),
    ("eury_mjann",     "M. jannaschii",      "Eury-H+",     "Yes", "Hyper", "data/genomes/m_jannaschii.fasta",                            "data/chromatin_gff/arch_mjannaschii.ft"),
    ("eury_pfur",      "P. furiosus",        "Eury-H+",     "Yes", "Hyper", "data/chromatin_genomes/arch_pfuriosus.fasta",                None),
    ("eury_tkod",      "T. kodakarensis",    "Eury-H+",     "Yes", "Hyper", "data/chromatin_genomes/arch_tkodakarensis.fasta",            "data/chromatin_gff/arch_tkodakarensis.ft"),
    ("eury_afulg",     "A. fulgidus",        "Eury-H+",     "Yes", "Hyper", "data/chromatin_genomes_step3/arch_afulgidus.fasta",          None),
    ("eury_mkand",     "M. kandleri",        "Eury-Dbl",    "Dbl", "Hyper", "data/chromatin_genomes_step3/arch_mkandleri.fasta",          None),
    ("thaum_nmar",     "N. maritimus",       "Thaum-TACK",  "Thm", "Meso",  "data/chromatin_genomes_step3/arch_nmaritimus.fasta",         "data/chromatin_gff/arch_nmaritimus.ft"),
    ("thaum_nvien",    "N. viennensis",      "Thaum-TACK",  "Thm", "Meso",  "data/chromatin_genomes_step3/arch_nviennensis.fasta",        None),
    ("halo_hsal",      "H. salinarum",       "Halo-Min",    "Min", "Meso",  "data/genomes/h_salinarum.fasta",                             None),
    ("thpl_tacid",     "T. acidophilum",     "Thermopl-H-", "HTa", "Therm", "data/chromatin_genomes_step3/arch_tacidophilum.fasta",       "data/chromatin_gff/arch_tacidophilum.ft"),
    ("thpl_tvolc",     "T. volcanium",       "Thermopl-H-", "HTa", "Therm", "data/chromatin_genomes_step3/arch_tvolcanium.fasta",         None),
    ("thpl_ptorr",     "P. oshimae/torrid.", "Thermopl-H-", "HTa", "Therm", "data/chromatin_genomes_step3/arch_ptorridus.fasta",          None),
    ("cren_sacid",     "S. acidocaldarius",  "Cren-H-",     "No",  "Hyper", "data/genomes/s_acidocaldarius.fasta",                        "data/chromatin_gff/arch_sacidocaldarius.ft"),
    ("cren_ssolf",     "S. solfataricus",    "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes_step3/arch_ssolfataricus.fasta",      None),
    ("cren_paero",     "P. aerophilum",      "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes/arch_paerophilum.fasta",              None),
    ("cren_pcal",      "P. calidifontis",    "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes_step3/arch_pcalidifontis.fasta",      None),
    ("cren_aper",      "A. pernix",          "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes/arch_apernix.fasta",                  None),
    ("cren_ihosp",     "I. hospitalis",      "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes_step3/arch_ihospitalis.fasta",        None),
    ("cren_tten",      "T. tenax",           "Cren-H-",     "No",  "Hyper", "data/chromatin_genomes_step3/arch_ttenax.fasta",             None),
]

# ==============================================================================
# 2. NEW ARCHAEA TO EXPAND PANEL TO ~60 COMPLETE GENOMES
# (id, label, clade, his_class, temp, esearch_query)
# ==============================================================================
NEW_ARCHAEA = [
    # More Asgard (complete chromosomes / large MAG chromosomes!)
    ("asg_loki2",     "Lokiarchaeia MAG",    "Asgard",      "Asg", "Meso",  '"Lokiarchaeia"[Organism] AND "complete genome"[Title] AND 2000000:10000000[SLEN]'),
    ("asg_thor",      "Thorarchaeia MAG",    "Asgard",      "Asg", "Meso",  '"Thorarchaeia"[Organism] AND 300000:10000000[SLEN]'),
    ("asg_odin",      "Odinarchaeia MAG",    "Asgard",      "Asg", "Therm", '"Odinarchaeia"[Organism] AND 200000:10000000[SLEN]'),
    ("asg_nyl",       "Nylarchaeia/Heim2",   "Asgard",      "Asg", "Meso",  '"Heimdallarchaeia"[Organism] AND "complete"[Title] AND 2000000:10000000[SLEN]'),
    # More Euryarchaeota Histone+ (diverse orders, mesophiles & hyperthermophiles)
    ("eury_mvolt",    "M. voltae",           "Eury-H+",     "Yes", "Meso",  '"Methanococcus voltae A3"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_maeol",    "M. aeolicus",         "Eury-H+",     "Yes", "Meso",  '"Methanococcus aeolicus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mvann",    "M. vannielii",        "Eury-H+",     "Yes", "Meso",  '"Methanococcus vannielii"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mstadt",   "M. stadtmanae",       "Eury-H+",     "Yes", "Meso",  '"Methanosphaera stadtmanae"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mmazei",   "M. mazei",            "Eury-H+",     "Yes", "Meso",  '"Methanosarcina mazei Go1"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mbark",    "M. barkeri",          "Eury-H+",     "Yes", "Meso",  '"Methanosarcina barkeri"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mboon",    "M. boonei",           "Eury-H+",     "Yes", "Meso",  '"Methanoregula boonei"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mlabr",    "M. labreanum",        "Eury-H+",     "Yes", "Meso",  '"Methanocorpusculum labreanum"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mmaris",   "M. marisnigri",       "Eury-H+",     "Yes", "Meso",  '"Methanoculleus marisnigri"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_mthsaet",  "M. thermophila",      "Eury-H+",     "Yes", "Therm", '"Methanothrix thermophila"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_phori",    "P. horikoshii",       "Eury-H+",     "Yes", "Hyper", '"Pyrococcus horikoshii OT3"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_pabys",    "P. abyssi",           "Eury-H+",     "Yes", "Hyper", '"Pyrococcus abyssi GE5"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_tgamm",    "T. gammatolerans",    "Eury-H+",     "Yes", "Hyper", '"Thermococcus gammatolerans"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_aprof",    "A. profundus",        "Eury-H+",     "Yes", "Hyper", '"Archaeoglobus profundus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("eury_fplac",    "F. placidus",         "Eury-H+",     "Yes", "Hyper", '"Ferroglobus placidus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    # More Halobacteria (repurposed HpyA/HstA!)
    ("halo_hvolc",    "H. volcanii",         "Halo-Min",    "Min", "Meso",  '"Haloferax volcanii"[Organism] AND 2000000:4000000[SLEN] AND refseq[filter]'),
    ("halo_hmari",    "H. marismortui",      "Halo-Min",    "Min", "Meso",  '"Haloarcula marismortui"[Organism] AND 2500000:4000000[SLEN] AND refseq[filter]'),
    ("halo_hwal",     "H. walsbyi",          "Halo-Min",    "Min", "Meso",  '"Haloquadratum walsbyi"[Organism] AND 2500000:4000000[SLEN] AND refseq[filter]'),
    ("halo_nphar",    "N. pharaonis",        "Halo-Min",    "Min", "Meso",  '"Natronomonas pharaonis"[Organism] AND 2000000:3500000[SLEN] AND refseq[filter]'),
    ("halo_hlacu",    "H. lacusprofundi",    "Halo-Min",    "Min", "Meso",  '"Halorubrum lacusprofundi"[Organism] AND 2000000:3500000[SLEN] AND refseq[filter]'),
    # More Thermoplasmatales (lost histones -> HTa!)
    ("thpl_facid",    "F. acidarmanus",      "Thermopl-H-", "HTa", "Therm", '"Ferroplasma acidarmanus"[Organism] AND 1200000:2500000[SLEN] AND refseq[filter]'),
    ("thpl_cdiv",     "C. divulgatum",       "Thermopl-H-", "HTa", "Therm", '"Cuniculiplasma divulgatum"[Organism] AND 1200000:2500000[SLEN] AND refseq[filter]'),
    # More Thaumarchaeota / Nitrososphaerota (TACK + histones!)
    ("thaum_npir",    "N. piranensis",       "Thaum-TACK",  "Thm", "Meso",  '"Nitrosopumilus piranensis"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("thaum_nadr",    "N. adriaticus",       "Thaum-TACK",  "Thm", "Meso",  '"Nitrosopumilus adriaticus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("thaum_ngarg",   "N. gargensis",        "Thaum-TACK",  "Thm", "Therm", '"Nitrososphaera gargensis"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("thaum_nfran",   "N. franklandianus",   "Thaum-TACK",  "Thm", "Meso",  '"Nitrosocosmicus franklandianus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("thaum_nurei",   "N. ureiphilus",       "Thaum-TACK",  "Thm", "Meso",  '"Nitrosopumilus ureiphilus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    # More Crenarchaeota (Histone- hyperthermophiles!)
    ("cren_pisl",     "P. islandicum",       "Cren-H-",     "No",  "Hyper", '"Pyrobaculum islandicum"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_smar",     "S. marinus",          "Cren-H-",     "No",  "Hyper", '"Staphylothermus marinus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_hbut",     "H. butylicus",        "Cren-H-",     "No",  "Hyper", '"Hyperthermus butylicus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_msed",     "M. sedula",           "Cren-H-",     "No",  "Hyper", '"Metallosphaera sedula"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_ahos",     "A. hospitalis",       "Cren-H-",     "No",  "Hyper", '"Acidianus hospitalis"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_cmaq",     "C. maquilingensis",   "Cren-H-",     "No",  "Hyper", '"Caldivirga maquilingensis"[Organism] AND "complete"[Title] AND refseq[filter]'),
    ("cren_damy",     "D. amylolyticus",     "Cren-H-",     "No",  "Hyper", '"Desulfurococcus amylolyticus"[Organism] AND "complete"[Title] AND refseq[filter]'),
    # Bonus phyla: Korarchaeota & Nanoarchaeota (DPANN)
    ("kor_kcryp",     "K. cryptum",          "Kor-H+",      "Yes", "Hyper", '"Candidatus Korarchaeum cryptum"[Organism] AND 1000000:2500000[SLEN] AND refseq[filter]'),
    ("dpann_nequi",   "N. equitans",         "DPANN-H+",    "Yes", "Hyper", '"Nanoarchaeum equitans"[Organism] AND 400000:700000[SLEN] AND refseq[filter]'),
]

# ==============================================================================
# 3. EXPANDED GIANT VIRUSES (reuse 10 from Step 2 + add 6 new ones!)
# ==============================================================================
EXISTING_GV = [
    ("gv_marseille",  "Marseillevirus",      "GV-H+", "Dbl", "Virus", "data/chromatin_genomes/gv_marseillevirus.fasta",       "data/chromatin_gff/gv_marseillevirus.ft"),
    ("gv_melbourne",  "Melbournevirus",      "GV-H+", "Dbl", "Virus", "data/chromatin_genomes/gv_melbournevirus.fasta",       None),
    ("gv_lausanne",   "Lausannevirus",       "GV-H+", "Dbl", "Virus", "data/chromatin_genomes/gv_lausannevirus.fasta",        None),
    ("gv_medusa",     "Medusavirus",         "GV-H+", "5H!", "Virus", "data/chromatin_genomes/gv_medusavirus.fasta",          "data/chromatin_gff/gv_medusavirus.ft"),
    ("gv_mimivirus",  "Mimivirus",           "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_mimivirus.fasta",            None),
    ("gv_megavirus",  "Megavirus chil.",     "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_megavirus.fasta",            None),
    ("gv_pitho",      "Pithovirus sib.",     "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_pithovirus.fasta",           None),
    ("gv_pbcv1",      "PBCV-1",              "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_pbcv1.fasta",                None),
    ("gv_pando_sal",  "Pandoravirus sal.",   "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_pandoravirus_salinus.fasta", None),
    ("gv_pando_dul",  "Pandoravirus dul.",   "GV-H-", "No",  "Virus", "data/chromatin_genomes/gv_pandoravirus_dulcis.fasta",  None),
]

NEW_GV = [
    ("gv_tunis",      "Tunisvirus",          "GV-H+", "Dbl", "Virus", '"Tunisvirus"[Organism] AND "complete"[Title] AND 250000:600000[SLEN]'),
    ("gv_noumea",     "Noumeavirus",         "GV-H+", "Dbl", "Virus", '"Noumeavirus"[Organism] AND "complete"[Title] AND 250000:600000[SLEN]'),
    ("gv_medusa_sth", "Medusavirus stheno",  "GV-H+", "5H!", "Virus", '"Medusavirus stheno"[Organism] AND 250000:600000[SLEN]'),
    ("gv_clandest",   "Clandestinovirus",    "GV-H+", "4H!", "Virus", '"Clandestinovirus"[Organism] AND 300000:800000[SLEN]'),
    ("gv_moumou",     "Moumouvirus",         "GV-H-", "No",  "Virus", '"Moumouvirus"[Organism] AND "complete"[Title] AND 800000:1500000[SLEN]'),
    ("gv_tupan",      "Tupanvirus",          "GV-H-", "No",  "Virus", '"Tupanvirus"[Organism] AND "complete"[Title] AND 1000000:2000000[SLEN]'),
    ("gv_cedrat",     "Cedratvirus",         "GV-H-", "No",  "Virus", '"Cedratvirus"[Organism] AND "complete"[Title] AND 400000:800000[SLEN]'),
    ("gv_pando_neo",  "Pandoravirus neo.",   "GV-H-", "No",  "Virus", '"Pandoravirus neocaledonia"[Organism] AND 1500000:3000000[SLEN]'),
]

manifest = []
seen_accs = set()


def ensure_ft(gid, fasta_path, existing_ft):
    if existing_ft and os.path.exists(existing_ft) and os.path.getsize(existing_ft) > 5_000:
        return existing_ft
    ft_out = os.path.join(FT_DIR, f"{gid}.ft")
    if os.path.exists(ft_out) and os.path.getsize(ft_out) > 5_000:
        return ft_out
    acc = first_acc_from_fasta(fasta_path)
    if not acc:
        return None
    try:
        data = efetch_text(acc, rettype="ft")
        if len(data) > 2_000:
            with open(ft_out, "wb") as f:
                f.write(data)
            time.sleep(0.35)
            return ft_out
    except Exception as e:
        print(f"  [FT-ERR] {gid} ({acc}): {e}")
    return None


print("=== 1. REGISTERING EXISTING ARCHAEA & FETCHING MISSING .ft FILES ===")
for gid, lbl, clade, his, temp, fpath, ftpath in EXISTING_ARCHAEA:
    if not os.path.exists(fpath):
        continue
    acc = first_acc_from_fasta(fpath)
    if acc:
        seen_accs.add(acc.split(".")[0])
    ft = ensure_ft(gid, fpath, ftpath)
    manifest.append({
        "id": gid, "label": lbl, "domain": "Archaea", "clade": clade,
        "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
    })
    print(f"[EXIST] {lbl:<20} {clade:<12} acc={acc:<14} ft={'OK' if ft else 'NO'}")

print("\n=== 2. FETCHING NEW ARCHAEA (FASTA + .ft) ===")
for gid, lbl, clade, his, temp, query in NEW_ARCHAEA:
    fpath = os.path.join(FASTA_DIR, f"{gid}.fasta")
    ftpath = os.path.join(FT_DIR, f"{gid}.ft")
    if os.path.exists(fpath) and os.path.getsize(fpath) > 100_000:
        acc = first_acc_from_fasta(fpath)
        if acc:
            seen_accs.add(acc.split(".")[0])
        ft = ensure_ft(gid, fpath, ftpath)
        manifest.append({
            "id": gid, "label": lbl, "domain": "Archaea", "clade": clade,
            "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
        })
        print(f"[SKIP]  {lbl:<20} {clade:<12} acc={acc}")
        continue
    try:
        hits = esearch_top_chrom(query, min_slen=200_000, max_slen=12_000_000)
        hits = [h for h in hits if h["acc"].split(".")[0] not in seen_accs]
        if not hits:
            print(f"[NONE]  {lbl:<20} ({query[:55]})")
            continue
        acc = hits[0]["acc"]
        data = efetch_text(acc, rettype="fasta")
        time.sleep(0.35)
        if not data.startswith(b">"):
            print(f"[FAIL]  {lbl}: non-FASTA")
            continue
        with open(fpath, "wb") as f:
            f.write(data)
        seen_accs.add(acc.split(".")[0])
        ft = ensure_ft(gid, fpath, None)
        hdr = data.split(b"\n", 1)[0].decode("ascii", errors="ignore")[:70]
        print(f"[OK]    {lbl:<20} {clade:<12} {len(data)/1e6:5.2f}Mb ft={'OK' if ft else 'NO'} | {hdr}")
        manifest.append({
            "id": gid, "label": lbl, "domain": "Archaea", "clade": clade,
            "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
        })
    except Exception as e:
        print(f"[ERR]   {lbl}: {e}")

print("\n=== 3. REGISTERING EXISTING & NEW GIANT VIRUSES ===")
for gid, lbl, clade, his, temp, fpath, ftpath in EXISTING_GV:
    if not os.path.exists(fpath):
        continue
    acc = first_acc_from_fasta(fpath)
    if acc:
        seen_accs.add(acc.split(".")[0])
    ft = ensure_ft(gid, fpath, ftpath)
    manifest.append({
        "id": gid, "label": lbl, "domain": "Virus", "clade": clade,
        "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
    })
    print(f"[EXIST] {lbl:<20} {clade:<12} acc={acc:<14} ft={'OK' if ft else 'NO'}")

for gid, lbl, clade, his, temp, query in NEW_GV:
    fpath = os.path.join(FASTA_DIR, f"{gid}.fasta")
    ftpath = os.path.join(FT_DIR, f"{gid}.ft")
    if os.path.exists(fpath) and os.path.getsize(fpath) > 100_000:
        acc = first_acc_from_fasta(fpath)
        ft = ensure_ft(gid, fpath, ftpath)
        manifest.append({
            "id": gid, "label": lbl, "domain": "Virus", "clade": clade,
            "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
        })
        print(f"[SKIP]  {lbl:<20} {clade:<12} acc={acc}")
        continue
    try:
        hits = esearch_top_chrom(query, min_slen=250_000, max_slen=3_500_000)
        hits = [h for h in hits if h["acc"].split(".")[0] not in seen_accs]
        if not hits:
            print(f"[NONE]  {lbl:<20}")
            continue
        acc = hits[0]["acc"]
        data = efetch_text(acc, rettype="fasta")
        time.sleep(0.35)
        if not data.startswith(b">"):
            continue
        with open(fpath, "wb") as f:
            f.write(data)
        seen_accs.add(acc.split(".")[0])
        ft = ensure_ft(gid, fpath, None)
        print(f"[OK]    {lbl:<20} {clade:<12} {len(data)/1e6:5.2f}Mb ft={'OK' if ft else 'NO'} | {acc}")
        manifest.append({
            "id": gid, "label": lbl, "domain": "Virus", "clade": clade,
            "his": his, "temp": temp, "acc": acc, "fasta": fpath, "ft": ft,
        })
    except Exception as e:
        print(f"[ERR]   {lbl}: {e}")

# ==============================================================================
# 4. REGISTER LOCAL BACTERIA & EUKARYOTES / ALVEOLATA BASELINES
# ==============================================================================
LOCAL_REFS = [
    # Bacteria
    ("bact_ecoli",  "E. coli K-12",       "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/ecoli_K12.fasta",               "data/genomes/ecoli_K12.gff"),
    ("bact_salm",   "S. enterica LT2",    "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/salmonella_LT2.fasta",          "data/genomes/salmonella_LT2.gff"),
    ("bact_synech", "Synechocystis",      "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/synech.fasta",                  None),
    ("bact_spyo",   "S. pyogenes",        "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/spyo.fasta",                    None),
    ("bact_saur",   "S. aureus",          "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/saur.fasta",                    None),
    ("bact_bsub",   "B. subtilis",        "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/b_subtilis.fasta",              None),
    ("bact_mtb",    "M. tuberculosis",    "Bacteria", "Bact-H-",   "No",   "Meso",  "data/genomes/m_tuberculosis.fasta",          "data/genomes/m_tuberculosis_H37Rv.gff"),
    ("bact_ttherm", "T. thermophilus",    "Bacteria", "Bact-H-",   "No",   "Hyper", "data/genomes/t_thermophilus.fasta",          None),
    # Eukaryotes + Alveolata
    ("euk_celeg",   "C. elegans chrI",    "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/genomes/c_elegans_chrI.fasta",          None),
    ("euk_drerio",  "D. rerio chr1",      "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/genomes/d_rerio_chr1.fasta",            None),
    ("euk_scerev",  "S. cerevisiae",      "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/genomes/s_cerevisiae.fasta",            "data/genomes/s_cerevisiae.gff"),
    ("euk_athal",   "A. thaliana chr1",   "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/genomes/arabidopsis_chr1.fna",          None),
    ("euk_hsap21",  "H. sapiens chr21",   "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/human_chr21.fasta",                     None),
    ("euk_mmus19",  "M. musculus chr19",  "Eukarya",  "Euk-Nuc",   "Nuc",  "Meso",  "data/genomes/m_musculus_chr19.fasta",        None),
    ("alv_cparv",   "C. parvum",          "Alveolata","Apic-Nuc",  "Nuc",  "Meso",  "data/chromatin_genomes_step3/api_cparvum.fasta",      None),
    ("alv_ttherm",  "T. thermophila",     "Alveolata","Cil-Nuc",   "Nuc",  "Meso",  "data/chromatin_genomes_step3/cil_tthermophila.fasta", None),
    ("alv_ptetr",   "P. tetraurelia",     "Alveolata","Cil-Nuc",   "Nuc",  "Meso",  "data/chromatin_genomes_step3/cil_ptetraurelia.fasta", None),
    ("alv_pfalc",   "P. falciparum",      "Alveolata","Apic-Nuc",  "Nuc",  "Meso",  "data/genomes/p_falciparum_full.fasta",       "data/genomes/p_falciparum.gff"),
    ("alv_tgond",   "T. gondii",          "Alveolata","Apic-Nuc",  "Nuc",  "Meso",  "data/chromatin_genomes_step3/api_tgondii.fasta",      None),
    ("alv_bmin",    "B. minutum (Dino)",  "Alveolata","Dino-DVNP", "DVNP", "Meso",  "data/chromatin_genomes_step3/dino_bminutum.fasta",    None),
    ("alv_pglac",   "P. glacialis (Dino)","Alveolata","Dino-DVNP", "DVNP", "Meso",  "data/chromatin_genomes_step3/dino_pglacialis.fasta",  None),
    ("alv_smic",    "S. microadr. (Dino)","Alveolata","Dino-DVNP", "DVNP", "Meso",  "data/chromatin_genomes_step3/dino_smicroad.fasta",    None),
]
for gid, lbl, dom, clade, his, temp, fpath, apath in LOCAL_REFS:
    if not os.path.exists(fpath):
        continue
    manifest.append({
        "id": gid, "label": lbl, "domain": dom, "clade": clade,
        "his": his, "temp": temp, "acc": first_acc_from_fasta(fpath),
        "fasta": fpath, "ft": apath if (apath and os.path.exists(apath)) else None,
    })

out_manifest = "paper16/data/master_manifest.json"
with open(out_manifest, "w") as f:
    json.dump(manifest, f, indent=2)

counts = {}
for m in manifest:
    counts[m["domain"]] = counts.get(m["domain"], 0) + 1
print(f"\nMaster manifest saved to {out_manifest}: {len(manifest)} total genomes -> {counts}")
