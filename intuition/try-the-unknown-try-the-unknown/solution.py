import math
def pick_machine(average_wins, plays, total_plays):
    # average_wins: each machine's average payout so far (0 if never played)
    # plays: how many times each machine has been played
    # total_plays: all plays so far
    # return the position of the machine to play next (0 = the first)
    if 0 in plays:
        return plays.index(0)
    
    best_score = -1
    best_machine = 0

    for i in range(len(average_wins)):
        exploitation = average_wins[i]
        exploration = math.sqrt((2 * math.log(total_plays)) / plays[i])
        score = exploitation + exploration
    
        if score > best_score:
            best_score = score
            best_machcine = i
    
    return best_machcine


    
