"""A stand-in for a chess engine, for the tests: a program that speaks UCI as Stockfish
does, and scores a move by the pieces left on the board after it.

``python tests/standin_engine.py`` is that program. It knows of depth and of lines kept only
what it has to repeat of them.
"""

import sys

import chess

WORTH = {chess.PAWN: 100, chess.KNIGHT: 300, chess.BISHOP: 300, chess.ROOK: 500,
         chess.QUEEN: 900, chess.KING: 0}


def scored(board: chess.Board) -> list[tuple[str, str]]:
    """Every legal move with its score as UCI writes one, the best first."""
    found = []
    for move in board.legal_moves:
        mover = board.turn
        board.push(move)
        if board.is_checkmate():
            found.append((-1_000_000, move.uci(), "mate 1"))
        else:
            lead = sum(WORTH[piece.piece_type] * (1 if piece.color == mover else -1)
                       for piece in board.piece_map().values())
            found.append((-lead, move.uci(), f"cp {lead}"))
        board.pop()
    return [(move, score) for _, move, score in sorted(found)]


def main() -> None:
    board, kept = chess.Board(), 1
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name Stand-in 1\noption name Threads type spin default 1 min 1 max 1\n"
                  "option name Hash type spin default 16 min 1 max 1024\n"
                  "option name MultiPV type spin default 1 min 1 max 256\nuciok")
        elif words[0] == "isready":
            print("readyok")
        elif words[0] == "setoption" and "MultiPV" in words:
            kept = int(words[-1])
        elif words[0] == "position":
            moves = words[words.index("moves") + 1:] if "moves" in words else []
            before = words[:words.index("moves")] if "moves" in words else words
            board = chess.Board() if before[1] == "startpos" else chess.Board(" ".join(before[2:]))
            for move in moves:
                board.push_uci(move)
        elif words[0] == "go":
            depth = words[words.index("depth") + 1] if "depth" in words else "1"
            lines = scored(board)
            for place, (move, score) in enumerate(lines[:kept], 1):
                print(f"info depth {depth} multipv {place} score {score} nodes 1 pv {move}")
            print(f"bestmove {lines[0][0] if lines else '(none)'}")
        elif words[0] == "quit":
            break
        sys.stdout.flush()


if __name__ == "__main__":
    main()
