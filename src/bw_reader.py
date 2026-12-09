#!/usr/bin/env python3
"""
Pure-Python UCSC BigWig reader (no C extensions required).
Supports uncompressed and zlib-compressed BigWig files (types 1=bedGraph, 2=varStep, 3=fixedStep).
"""

import struct
import zlib
import numpy as np


def read_bigwig(path):
    """Read a BigWig file and return dict {chrom_name: np.ndarray(float32, length=chrom_size)}."""
    with open(path, "rb") as f:
        data = f.read()

    magic = struct.unpack_from("<I", data, 0)[0]
    if magic == 0x888FFC26:
        bo = "<"
    elif magic == 0x26FC8F88:
        bo = ">"
    else:
        raise ValueError(f"Not a BigWig file (magic=0x{magic:08x})")

    (version, zoom_levels, chrom_tree_offset, full_data_offset, full_index_offset,
     field_count, defined_field_count, auto_sql_offset, total_summary_offset,
     uncompress_buf_size, reserved) = struct.unpack_from(bo + "HHQQQHHQQIQ", data, 4)

    # 1. Parse B+ tree of chromosomes
    chroms = {}  # id -> (name, size)
    bt_magic, block_size, key_size, val_size, item_count = struct.unpack_from(bo + "IIIIQ", data, chrom_tree_offset)
    assert bt_magic == 0x78CA8C91, f"Bad B+tree magic: 0x{bt_magic:x}"

    def walk_btree(off):
        is_leaf, _, cnt = struct.unpack_from(bo + "BBH", data, off)
        pos = off + 4
        if is_leaf:
            for _ in range(cnt):
                k = data[pos:pos + key_size].split(b"\x00", 1)[0].decode("ascii", "ignore")
                pos += key_size
                cid, csize = struct.unpack_from(bo + "II", data, pos)
                pos += 8
                chroms[cid] = (k, csize)
        else:
            for _ in range(cnt):
                pos += key_size
                child_off = struct.unpack_from(bo + "Q", data, pos)[0]
                pos += 8
                walk_btree(child_off)

    walk_btree(chrom_tree_offset + 32)
    arrays = {cid: np.zeros(csize, dtype=np.float32) for cid, (_, csize) in chroms.items()}

    # 2. Walk R-tree index to find all data blocks
    rt_magic = struct.unpack_from(bo + "I", data, full_index_offset)[0]
    assert rt_magic == 0x2468ACE0, f"Bad R-tree magic: 0x{rt_magic:x}"

    blocks = []

    def walk_rtree(off):
        is_leaf, _, cnt = struct.unpack_from(bo + "BBH", data, off)
        pos = off + 4
        if is_leaf:
            for _ in range(cnt):
                _, _, _, _, d_off, d_size = struct.unpack_from(bo + "IIIIQQ", data, pos)
                pos += 32
                blocks.append((d_off, d_size))
        else:
            for _ in range(cnt):
                child_off = struct.unpack_from(bo + "Q", data, pos + 16)[0]
                pos += 24
                walk_rtree(child_off)

    walk_rtree(full_index_offset + 48)

    # 3. Decode each data block
    for d_off, d_size in blocks:
        raw = data[d_off:d_off + d_size]
        if uncompress_buf_size > 0:
            raw = zlib.decompress(raw)
        cid, c_start, c_end, item_step, item_span, btype, _, item_cnt = struct.unpack_from(bo + "IIIIIBBH", raw, 0)
        arr = arrays.get(cid)
        if arr is None:
            continue
        pos = 24
        if btype == 1:  # bedGraph
            for _ in range(item_cnt):
                s0, e0, val = struct.unpack_from(bo + "IIf", raw, pos)
                pos += 12
                arr[s0:e0] = val
        elif btype == 2:  # varStep
            for _ in range(item_cnt):
                s0, val = struct.unpack_from(bo + "If", raw, pos)
                pos += 8
                arr[s0:s0 + item_span] = val
        elif btype == 3:  # fixedStep
            vals = np.frombuffer(raw, dtype=bo + "f4", count=item_cnt, offset=pos)
            if item_step == 1 and item_span == 1:
                arr[c_start:c_start + item_cnt] = vals
            else:
                for i, val in enumerate(vals):
                    s0 = c_start + i * item_step
                    arr[s0:s0 + item_span] = val

    return {chroms[cid][0]: arrays[cid] for cid in chroms}


if __name__ == "__main__":
    import sys
    bw = read_bigwig(sys.argv[1])
    for k, v in bw.items():
        print(f"  {k:<40} len={len(v):>9d} mean={v.mean():.4f} max={v.max():.2f} nonzero={(v>0).mean()*100:.1f}%")
