#!/usr/bin/env python3
"""Futoshiki Blitz solver: bitmask domains, queue-driven propagation
(row/column singletons, inequality bounds, hidden singles) and MRV
backtracking search. Pure stdlib, deterministic, no network.

Modes:
  file  - reads the single batch file in $MAKEFUN_INPUT_DIR (fallback
          /input) and writes <id>.out to $MAKEFUN_OUTPUT_DIR (fallback
          /output). This is the grading mode.
  stdin - when no input file exists, reads stdin and writes stdout.
"""
import os
import sys

# Lookup tables over 8-bit masks: lowest / highest value present.
_LO = [0] * 256
_HI = [0] * 256
for _m in range(1, 256):
    _LO[_m] = (_m & -_m).bit_length()
    _HI[_m] = _m.bit_length()
# _LOWMASK[v]: values 1..v-1 ; _HIGHMASK[v]: values v+1..8 (within full 8 bits)
_LOWMASK = [0] * 9
_HIGHMASK = [0] * 9
for _v in range(9):
    _LOWMASK[_v] = (1 << (_v - 1)) - 1 if _v else 0
    _HIGHMASK[_v] = 255 & ~((1 << _v) - 1)

class Puzzle:
    __slots__ = ("n", "nn", "full", "peers", "ineq", "units")

    def __init__(self, n, givens, ineqs):
        self.n = n
        self.nn = n * n
        self.full = (1 << n) - 1
        # peers[i]: all cells sharing row or column with i (not i itself)
        peers = []
        for r in range(n):
            for c in range(n):
                ps = []
                for cc in range(n):
                    if cc != c:
                        ps.append(r * n + cc)
                for rr in range(n):
                    if rr != r:
                        ps.append(rr * n + c)
                peers.append(tuple(ps))
        self.peers = peers
        # units: rows then columns, for hidden singles
        units = []
        for r in range(n):
            units.append(tuple(range(r * n, r * n + n)))
        for c in range(n):
            units.append(tuple(range(c, n * n, n)))
        self.units = tuple(units)
        # ineq[i]: (j, less) with less True meaning cell i < cell j
        ineq = [[] for _ in range(self.nn)]
        for a, b in ineqs:
            ineq[a].append((b, True))
            ineq[b].append((a, False))
        self.ineq = ineq


def _propagate(puz, masks, seeds):
    """Queue-driven propagation from the seed cells. Returns False on
    contradiction. Seeds are the cells whose domain just changed; the
    caller guarantees every other cell is already at a fixpoint."""
    n = puz.n
    nn = puz.nn
    peers = puz.peers
    ineq = puz.ineq
    full = puz.full
    LO = _LO
    HI = _HI
    LOWMASK = _LOWMASK
    HIGHMASK = _HIGHMASK
    queue = list(seeds)
    inq = bytearray(nn)
    for i in queue:
        inq[i] = 1
    head = 0
    while True:
        # --- queue phase ---
        while head < len(queue):
            i = queue[head]
            head += 1
            inq[i] = 0
            m = masks[i]
            if m == 0:
                return False
            m0 = m
            if m & (m - 1) == 0:  # singleton: remove value from peers
                bit = m
                for j in peers[i]:
                    mj = masks[j]
                    if mj & bit:
                        mj &= ~bit
                        if mj == 0:
                            return False
                        masks[j] = mj
                        if not inq[j]:
                            queue.append(j)
                            inq[j] = 1
            # inequality bounds against neighbours
            for j, less in ineq[i]:
                mj = masks[j]
                if less:  # i < j : i < max(j), j > min(i)
                    keep = LOWMASK[HI[mj]]
                    if m & ~keep:
                        m &= keep
                        if m == 0:
                            return False
                        masks[i] = m
                    keepj = HIGHMASK[LO[m]]
                    if mj & ~keepj:
                        mj &= keepj
                        if mj == 0:
                            return False
                        masks[j] = mj
                        if not inq[j]:
                            queue.append(j)
                            inq[j] = 1
                else:  # j < i : j < max(i), i > min(j)
                    keep = LOWMASK[HI[m]]
                    if mj & ~keep:
                        mj &= keep
                        if mj == 0:
                            return False
                        masks[j] = mj
                        if not inq[j]:
                            queue.append(j)
                            inq[j] = 1
                    keepi = HIGHMASK[LO[mj]]
                    if m & ~keepi:
                        m &= keepi
                        if m == 0:
                            return False
                        masks[i] = m
            # cell i itself may have shrunk (possibly to a singleton)
            # during the inequality pass: reprocess it so its value
            # leaves its row/column peers.
            if masks[i] != m0 and not inq[i]:
                queue.append(i)
                inq[i] = 1
        # solved already? skip the hidden-singles sweep then.
        solved = True
        for i in range(nn):
            if masks[i] & (masks[i] - 1):
                solved = False
                break
        if solved:
            return True
        # --- hidden singles sweep (row/column) ---
        # For each unit, values occurring in exactly one cell: OR all masks,
        # track values seen twice via pairwise AND; `once` holds the rest.
        found = False
        for cells in puz.units:
            acc = 0
            twice = 0
            for i in cells:
                m = masks[i]
                twice |= m & acc
                acc |= m
            once = acc & ~twice
            while once:
                bit = once & -once
                once ^= bit
                for i in cells:
                    if masks[i] & bit:
                        if masks[i] != bit:
                            masks[i] = bit
                            if not inq[i]:
                                queue.append(i)
                                inq[i] = 1
                            found = True
                        break
        if not found:
            return True
        # loop back: propagate the newly fixed singletons


class _TooHard(Exception):
    pass


_NODE_BUDGET = [0]


def _probe(puz, masks):
    """Singleton-consistency probing at the root: for each open cell and
    each candidate value, try it under propagation; a value that leads to
    a contradiction is removed for good. Only used at the root, where it
    can collapse the search tree of sparse puzzles."""
    nn = puz.nn
    while True:
        changed = False
        for i in range(nn):
            m = masks[i]
            if m & (m - 1) == 0:
                continue
            v = 0
            mm = m
            while mm:
                if mm & 1:
                    trial = list(masks)
                    trial[i] = 1 << v
                    if not _propagate(puz, trial, (i,)):
                        m &= ~(1 << v)
                        if m == 0:
                            return False
                        masks[i] = m
                        changed = True
                mm >>= 1
                v += 1
        if not changed:
            return True
        if not _propagate(puz, masks, range(nn)):
            return False


def _search(puz, masks, seeds):
    _NODE_BUDGET[0] -= 1
    if _NODE_BUDGET[0] < 0:
        raise _TooHard()
    if not _propagate(puz, masks, seeds):
        return None
    nn = puz.nn
    # MRV: fewest candidates > 1
    best = -1
    best_cnt = 99
    for i in range(nn):
        m = masks[i]
        if m & (m - 1):
            c = m.bit_count()
            if c < best_cnt:
                best_cnt = c
                best = i
                if c == 2:
                    break
    if best < 0:  # all singleton: solved
        return masks
    m = masks[best]
    v = 0
    while m:
        if m & 1:
            child = list(masks)
            child[best] = 1 << v
            sol = _search(puz, child, (best,))
            if sol is not None:
                return sol
        m >>= 1
        v += 1
    return None


def solve_puzzle(n, givens, ineqs):
    puz = Puzzle(n, givens, ineqs)
    masks = [puz.full] * puz.nn
    for idx, val in enumerate(givens):
        if val:
            masks[idx] = 1 << (val - 1)
    if not _propagate(puz, masks, range(puz.nn)):
        raise ValueError("no solution")
    # Fast path: plain search. Only when the tree grows past the budget
    # do we pay for root probing, which collapses sparse puzzles.
    _NODE_BUDGET[0] = 1500
    try:
        sol = _search(puz, masks, range(puz.nn))
    except _TooHard:
        if not _probe(puz, masks):
            raise ValueError("no solution")
        _NODE_BUDGET[0] = 1 << 30
        sol = _search(puz, masks, range(puz.nn))
    if sol is None:
        raise ValueError("no solution")
    out = []
    for r in range(n):
        row = []
        for c in range(n):
            row.append(str(sol[r * n + c].bit_length()))
        out.append(" ".join(row))
    return out


def solve_all(data):
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        givens = nums[pos:pos + n * n]
        pos += n * n
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        out_lines.extend(solve_puzzle(n, givens, ineqs))
    return "\n".join(out_lines) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if files:
        os.makedirs(out_dir, exist_ok=True)
        for name in files:
            with open(os.path.join(in_dir, name), "rb") as fh:
                data = fh.read()
            result = solve_all(data)
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_all(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
