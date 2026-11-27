"""Training-only features. Tile IDs in riichienv 0.4.10 hands are physical (0..135)."""
import numpy as np
from riichienv import calculate_shanten, HandEvaluator

ORACLE_DIM = 288
RED = (16, 52, 88)


def dora_type(indicator):
    tile = indicator // 4
    start, size = (tile // 9 * 9, 9) if tile < 27 else ((27, 4) if tile < 31 else (31, 3))
    return start + (tile - start + 1) % size


def extract_oracle(env, actor, live_wall_left, anchor=0.):
    z = np.zeros(ORACLE_DIM, dtype=np.float32)
    hands, melds = env.hands, env.melds
    dora = [dora_type(t) for t in env.dora_indicators]
    declared, reach, furiten = env.riichi_declared, env.riichi_stage, env.missed_agari_doujun
    scores = env.scores()
    for relative in range(4):
        seat = (actor + relative) % 4
        hand, sets = hands[seat], melds[seat]
        # The native shanten routine groups physical tiles internally.
        shanten = calculate_shanten(hand)
        tenpai = shanten <= 0
        waits = []
        if tenpai:
            if len(hand) % 3 == 1:
                waits = HandEvaluator(hand, sets).get_waits()
            else:
                waits = sorted({w for i in range(len(hand)) for w in
                                HandEvaluator(hand[:i] + hand[i + 1:], sets).get_waits()})
        tiles = [*hand, *(t for meld in sets for t in meld.tiles)]
        count = sum(dora.count(t // 4) + (t in RED) for t in tiles)
        start = 111 + relative * 8
        z[start:start + 8] = (tenpai, shanten / 8, len(waits) / 10, declared[seat],
                              sum(m.opened for m in sets) / 4, count / 8, env.oya == seat,
                              furiten[seat] or reach[seat])
        if relative:
            index = relative - 1
            z[index*34:(index+1)*34] = np.bincount(np.asarray(hand)//4, minlength=34) / 4
            z[102+index*3:105+index*3] = [t in hand for t in RED]
            z[143+index*34 + np.asarray(waits, dtype=int)] = 1
        z[283+relative] = (scores[seat] - 25000) / 30000
    z[245:279] = np.bincount(np.asarray(env.wall, dtype=int)//4, minlength=34) / 4
    z[279:283] = ((env.round_wind * 4 + env.kyoku_idx) / 12, env.honba / 5,
                  env.riichi_sticks / 5, live_wall_left / 70)
    z[-1] = anchor
    return z
