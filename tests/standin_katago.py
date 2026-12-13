"""A stand-in for KataGo's analysis engine, for the tests: a program that answers a question
as KataGo does, with a policy that likes the middle of the board.

``python tests/standin_katago.py analysis -config FILE -model FILE`` is that program.
"""

import json
import sys


def policy(size: int, stones: list[list[str]]) -> list[float]:
    """A weight for each point, row by row from the top, and for a pass: -1 on a stone, and
    more the nearer the middle."""
    taken = {point.upper() for _, point in stones}
    columns = "ABCDEFGHJKLMNOPQRST"
    weights = []
    for row in range(size):
        for column in range(size):
            name = f"{columns[column]}{size - row}"
            middle = (size - 1) / 2
            weights.append(-1.0 if name in taken
                           else 1.0 / (1.0 + abs(row - middle) + abs(column - middle)))
    total = sum(weight for weight in weights if weight > 0) + 0.001
    return [weight / total if weight > 0 else weight for weight in weights] + [0.001 / total]


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        question = json.loads(line)
        if question.get("action") == "query_version":
            answer = {"id": question["id"], "action": "query_version", "version": "stand-in 1"}
        else:
            answer = {"id": question["id"], "isDuringSearch": False, "moveInfos": [],
                      "rootInfo": {"asked": question["overrideSettings"]["humanSLProfile"]},
                      "policy": policy(question["boardXSize"], question["initialStones"])}
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
