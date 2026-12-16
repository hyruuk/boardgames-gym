"""Chess problems made from the rules alone, for the stages of a course that come before any
puzzle: how each piece moves, taking, check, checkmate and stalemate, mating a lone king,
castling, taking en passant, promotion, and what the pieces are worth.

``python -m boardgames_gym.games.chess.basics`` writes the pack ``basics`` again, to the last
byte: every position follows from :data:`SEED`. Each answer is python-chess's, and a problem
is kept only when the rules give it one answer. The problems are this repository's own work,
given to the public domain (CC0-1.0).

White is to move in every problem once its setup is played, and every question is about
white, so the board is seen from white's side whatever the answer. The kinds of problem, by
the category of ``categories.toml`` that teaches them:

``pieces.rook`` and the five other pieces (stage 1)
    ``move``: the piece goes to the marked square, an empty square that no other move
    reaches. ``reach``: "Can the white rook go to the marked square?", as many yes as no.
    Where it cannot, the square looks as if it could: on its line behind a piece, a square
    its way of moving misses, or for the king a square the other side attacks.
``pieces.capture`` (stage 1)
    The one black piece that can be taken, which nothing guards.
``rules.check``, ``rules.checkmate``, ``rules.stalemate`` (stage 2)
    "Is white in check?", where in the positions that are not, a black piece looks at the
    king through another piece, a knight stands near it, or a pawn in front of it. "Is white
    checkmated?" and "Is it stalemate, with white to move?" are asked after black's last
    move, which the script plays; where the answer is no, white has one to three moves.
``mate.lone-king`` (stage 2)
    White mates a lone king in one move, with a queen, a rook or two rooks.
``rules.castling``, ``rules.en-passant``, ``rules.promotion`` (stage 2)
    To play: castle on the side named, take en passant after black's pawn moved two
    squares, promote the pawn (to any piece). To judge: "Can white castle kingside now?",
    and queenside, where the king and both rooks stand at home with the right to castle, so
    that what stops a castling is on the board: a piece between, a check, an attacked
    square. "Can white take en passant now?", after black's last pawn move.
``material.worth``, ``material.count``, ``material.safe-capture`` (stage 3)
    A choice among captures that are all safe: which wins the most. "Does white have more
    material?", as many yes as no, and in half of them the side with more pieces has less
    material. A choice among captures of which one is safe and the others lose material.
"""

from __future__ import annotations

import sys
import zlib
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import chess

from boardgames_gym.core.rng import Draws, mix
from boardgames_gym.game import Game, make_game
from boardgames_gym.problems.categories import categories_of
from boardgames_gym.problems.derive import asked_in
from boardgames_gym.problems.files import save
from boardgames_gym.problems.model import Candidate, Problem, check

from .problems import pool_of

#: What every draw of the generator follows from.
SEED = 1
#: How many problems of each kind the pack has.
EACH = 96
#: The pieces, by the name a problem gives them.
NAMES = {chess.ROOK: "rook", chess.BISHOP: "bishop", chess.QUEEN: "queen",
         chess.KING: "king", chess.KNIGHT: "knight", chess.PAWN: "pawn"}
#: What a piece is worth, in pawns.
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
#: Where a problem comes from, as each says it.
PROVENANCE = {"generator": "boardgames_gym.games.chess.basics", "seed": SEED,
              "licence": "CC0-1.0"}
_FOLDER = Path(__file__).parent / "packs"
_EDGE = [square for square in chess.SQUARES
         if chess.square_file(square) in (0, 7) or chess.square_rank(square) in (0, 7)]


def _draws(what: str) -> Draws:
    """The draws for one kind of problem, by its name: the same whatever else is made."""
    return Draws(mix(SEED, zlib.crc32(what.encode())))


def _placed(draws: Draws, pieces: list[tuple[int, bool]], white_to_move: bool = True,
            king_on: list[int] | None = None, fixed: dict[int, chess.Piece] | None = None,
            kept_empty: tuple[int, ...] = ()) -> tuple[chess.Board, list[int]] | None:
    """A board with the two kings and ``pieces`` (kind and colour) on squares drawn from the
    seed, and where each of ``pieces`` stands. The white king stands on one of ``king_on``
    when it is given, the pieces of ``fixed`` on their squares, nothing on ``kept_empty``,
    and a pawn never on the first or the last row. None when what was drawn is no position
    to play from: two kings side by side, the side not to move in check, a game over."""
    fixed = fixed or {}
    free = [square for square in chess.SQUARES if square not in fixed and square not in kept_empty]
    squares = draws.shuffled(free)
    white_king = draws.choice(king_on) if king_on else squares[0]
    if white_king not in free:
        return None
    rest = iter(square for square in squares if square != white_king)
    black_king = next(rest)
    if chess.square_distance(white_king, black_king) < 2:
        return None
    board = chess.Board(None)
    for square, piece in fixed.items():
        board.set_piece_at(square, piece)
    board.set_piece_at(white_king, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(black_king, chess.Piece(chess.KING, chess.BLACK))
    placed = []
    for kind, colour in pieces:
        square = next(square for square in rest
                      if kind != chess.PAWN or chess.square_rank(square) not in (0, 7))
        board.set_piece_at(square, chess.Piece(kind, colour))
        placed.append(square)
    board.turn = white_to_move
    if not board.is_valid() or board.is_game_over():
        return None
    return board, placed


def _after(board: chess.Board, move: chess.Move) -> chess.Board:
    """The board once ``move`` is played: a copy."""
    played = board.copy(stack=False)
    played.push(move)
    return played


def _is_safe(board: chess.Board, move: chess.Move) -> bool:
    """Whether nothing can take back on the square that ``move`` goes to."""
    after = _after(board, move)
    return not any(answer.to_square == move.to_square for answer in after.legal_moves)


# ---- stage 1: the pieces --------------------------------------------------------------

def _subject(draws: Draws, kind: int, others: int) -> tuple[chess.Board, int] | None:
    """A board on which white's piece of ``kind`` is free to move, and its square: white's
    only piece of that kind, not pinned, white not in check. ``others`` more pieces stand on
    the board: pawns of either side, and beside a pawn black pawns and a white piece; beside
    the king, now and then a black piece that attacks squares near it."""
    if kind == chess.PAWN:
        pieces = [(chess.PAWN, chess.WHITE)] + [(chess.PAWN, chess.BLACK)] * others
        pieces.append((draws.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK)), chess.WHITE))
    else:
        pieces = [] if kind == chess.KING else [(kind, chess.WHITE)]
        pieces += [(chess.PAWN, draws.choice((chess.WHITE, chess.BLACK)))
                   for _ in range(others)]
        if kind == chess.KING and draws.below(2):
            pieces.append((draws.choice((chess.ROOK, chess.BISHOP, chess.KNIGHT)), chess.BLACK))
    drawn = _placed(draws, pieces)
    if drawn is None:
        return None
    board, placed = drawn
    own = board.king(chess.WHITE) if kind == chess.KING else placed[0]
    if (board.is_check() or board.is_pinned(chess.WHITE, own)
            or len(board.pieces(kind, chess.WHITE)) != 1):
        return None
    return board, own


def _goes_to(board: chess.Board, square: int) -> list[int]:
    """The empty squares the piece on ``square`` can go to, in order."""
    return sorted({move.to_square for move in board.legal_moves
                   if move.from_square == square and board.piece_at(move.to_square) is None})


def _offsets(square: int, steps: list[tuple[int, int]]) -> list[int]:
    """The squares at these steps (files, rows) from ``square`` that are on the board."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    return [chess.square(file + across, rank + up) for across, up in steps
            if 0 <= file + across < 8 and 0 <= rank + up < 8]


_DIAGONAL = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
_STRAIGHT = [(1, 0), (-1, 0), (0, 1), (0, -1)]
_JUMPS = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
#: Steps that a piece's way of moving misses and a beginner may take for one of its own.
_MISSED = {chess.ROOK: _DIAGONAL, chess.BISHOP: _STRAIGHT, chess.QUEEN: _JUMPS,
           chess.KNIGHT: [(2, 0), (-2, 0), (0, 2), (0, -2), *_DIAGONAL,
                          (2, 2), (2, -2), (-2, 2), (-2, -2)],
           chess.KING: [(across, up) for across in range(-2, 3) for up in range(-2, 3)
                        if (across, up) != (0, 0)],
           chess.PAWN: [(-1, 1), (1, 1), (0, 2), (0, -1), (-1, 0), (1, 0)]}


def _tempting(board: chess.Board, square: int) -> list[int]:
    """Empty squares the piece on ``square`` cannot go to, and that look as if it could: on
    its lines behind a piece, and the squares its way of moving misses (for the king, those
    two away and those the other side attacks)."""
    piece = board.piece_at(square)
    near = _offsets(square, _MISSED[piece.piece_type])
    if piece.piece_type in (chess.ROOK, chess.BISHOP, chess.QUEEN):
        alone = chess.Board(None)
        alone.set_piece_at(square, piece)
        near += list(alone.attacks(square))
    can = set(_goes_to(board, square))
    return sorted({other for other in near if board.piece_at(other) is None} - can)


def piece_moves(game: Game, kind: int) -> list[Problem]:
    """White moves its piece of ``kind`` to the marked square: an empty square that no
    other move reaches."""
    name, draws, made = NAMES[kind], _draws(f"move/{kind}"), []
    while len(made) < EACH:
        drawn = _subject(draws, kind, 1 + draws.below(3))
        if drawn is None:
            continue
        board, own = drawn
        alone = [move for move in board.legal_moves if move.from_square == own
                 and board.piece_at(move.to_square) is None and not move.promotion
                 and sum(other.to_square == move.to_square for other in board.legal_moves) == 1]
        if len(alone) < 2:
            continue
        move = draws.choice(alone)
        made.append(Problem(
            f"{name}-move-{len(made) + 1:03d}", board.fen(), line=(move.uci(),),
            marks=(chess.square_name(move.to_square),),
            prompt=f"white: move the {name} to the marked square"))
    return made


def piece_reaches(game: Game, kind: int) -> list[Problem]:
    """"Can the white piece go to the marked square?", yes and no in turn; where it cannot,
    the square looks as if it could."""
    name, draws, made = NAMES[kind], _draws(f"reach/{kind}"), []
    while len(made) < EACH:
        answer = len(made) % 2 == 0
        drawn = _subject(draws, kind, 2 + draws.below(3))
        if drawn is None:
            continue
        board, own = drawn
        squares = _goes_to(board, own) if answer else _tempting(board, own)
        if not squares or not _goes_to(board, own):
            continue
        made.append(Problem(
            f"{name}-reach-{len(made) + 1:03d}", board.fen(), format="judge",
            question=f"Can the white {name} go to the marked square?", answer=answer,
            marks=(chess.square_name(draws.choice(squares)),)))
    return made


def captures(game: Game) -> list[Problem]:
    """White takes the one black piece that can be taken, which nothing guards."""
    draws, made = _draws("capture"), []
    kinds = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.PAWN)
    while len(made) < EACH:
        pieces = [(draws.choice(kinds), chess.WHITE), (draws.choice(kinds), chess.BLACK),
                  (draws.choice(kinds), chess.BLACK)]
        pieces += [(chess.PAWN, draws.choice((chess.WHITE, chess.BLACK)))
                   for _ in range(draws.below(3))]
        drawn = _placed(draws, pieces)
        if drawn is None or drawn[0].is_check():
            continue
        board = drawn[0]
        taking = [move for move in board.legal_moves if board.is_capture(move)]
        if (len(taking) != 1 or taking[0].promotion
                or board.is_attacked_by(chess.BLACK, taking[0].to_square)):
            continue
        made.append(Problem(f"capture-{len(made) + 1:03d}", board.fen(),
                            line=(taking[0].uci(),), prompt="white: take a black piece"))
    return made


# ---- stage 2: check and mate, and the moves of their own ----------------------------

def _looks_like_check(board: chess.Board) -> bool:
    """Whether a black piece seems to attack the white king and does not: a rook, a bishop
    or a queen whose line to it is blocked, a knight near it, a pawn in front of it."""
    king = board.king(chess.WHITE)
    for square, piece in sorted(board.piece_map().items()):
        if piece.color == chess.WHITE or piece.piece_type == chess.KING:
            continue
        if piece.piece_type in (chess.ROOK, chess.BISHOP, chess.QUEEN):
            alone = chess.Board(None)
            alone.set_piece_at(square, piece)
            if king in alone.attacks(square):
                return True
        elif piece.piece_type == chess.KNIGHT and chess.square_distance(square, king) <= 2:
            return True
        elif piece.piece_type == chess.PAWN and square - 8 == king:
            return True
    return False


def _question(game: Game, judgement: str) -> str:
    """The game's words for one of its judgements, asked of white."""
    return game.judgements[judgement].format(side="white")


def checks(game: Game) -> list[Problem]:
    """"Is white in check?", yes and no in turn; where it is not, a black piece seems to
    attack the king."""
    draws, made = _draws("check"), []
    attackers = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
    blockers = (chess.PAWN, chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK)
    while len(made) < EACH:
        answer = len(made) % 2 == 0
        pieces = [(draws.choice(attackers), chess.BLACK) for _ in range(1 + draws.below(2))]
        pieces += [(draws.choice(blockers), draws.choice((chess.WHITE, chess.BLACK)))
                   for _ in range(1 + draws.below(3))]
        drawn = _placed(draws, pieces)
        if drawn is None or game.judge(game.decode(drawn[0].fen()), "check") != answer:
            continue
        if not answer and not _looks_like_check(drawn[0]):
            continue
        made.append(Problem(f"check-{len(made) + 1:03d}", drawn[0].fen(), format="judge",
                            question=_question(game, "check"), answer=answer))
    return made


def _last_moves(game: Game, judgement: str, what: str, fits: Callable[[chess.Board], bool],
                pieces: Callable[[Draws], list[tuple[int, bool]]]) -> list[Problem]:
    """``judgement`` asked after black's last move, which the script plays: yes and no in
    turn, the black move drawn among those after which the answer is the one wanted and
    ``fits`` the board (for a no, white has a few moves)."""
    draws, made = _draws(what), []
    while len(made) < EACH:
        answer = len(made) % 2 == 0
        drawn = _placed(draws, pieces(draws), white_to_move=False, king_on=_EDGE)
        if drawn is None:
            continue
        board = drawn[0]
        fitting = []
        for move in board.legal_moves:
            after = _after(board, move)
            if game.judge(game.decode(after.fen()), judgement) == answer and (
                    answer or fits(after)):
                fitting.append(move)
        if not fitting:
            continue
        made.append(Problem(
            f"{what}-{len(made) + 1:03d}", board.fen(), format="judge",
            setup=(draws.choice(fitting).uci(),), question=_question(game, judgement),
            answer=answer))
    return made


def checkmates(game: Game) -> list[Problem]:
    """"Is white checkmated?" after black's last move; where it is not, white is in check
    and has one to three moves."""
    def pieces(draws: Draws) -> list[tuple[int, bool]]:
        attacking = (chess.QUEEN, chess.ROOK, chess.ROOK, chess.BISHOP, chess.KNIGHT)
        defending = (chess.PAWN, chess.PAWN, chess.PAWN, chess.KNIGHT, chess.BISHOP)
        return ([(draws.choice(attacking), chess.BLACK) for _ in range(1 + draws.below(3))]
                + [(draws.choice(defending), chess.WHITE) for _ in range(draws.below(4))])

    def escapes(after: chess.Board) -> bool:
        return after.is_check() and 1 <= after.legal_moves.count() <= 3

    return _last_moves(game, "checkmate", "checkmate", escapes, pieces)


def stalemates(game: Game) -> list[Problem]:
    """"Is it stalemate, with white to move?" after black's last move; where it is not,
    white is not in check and has one or two moves."""
    def pieces(draws: Draws) -> list[tuple[int, bool]]:
        return ([(draws.choice((chess.QUEEN, chess.QUEEN, chess.ROOK)), chess.BLACK)]
                + [(draws.choice((chess.ROOK, chess.BISHOP, chess.KNIGHT)), chess.BLACK)
                   for _ in range(draws.below(2))]
                + [(chess.PAWN, chess.WHITE) for _ in range(draws.below(3))])

    def nearly(after: chess.Board) -> bool:
        return not after.is_check() and 1 <= after.legal_moves.count() <= 2

    return _last_moves(game, "stalemate", "stalemate", nearly, pieces)


def lone_king_mates(game: Game) -> list[Problem]:
    """White mates a lone king in one move, with a queen, a rook or two rooks; any mate is
    right."""
    draws, made = _draws("lone-king"), []
    sets = ((chess.QUEEN,), (chess.ROOK,), (chess.ROOK, chess.ROOK))
    while len(made) < EACH:
        pieces = [(kind, chess.WHITE) for kind in sets[len(made) % len(sets)]]
        drawn = _placed(draws, pieces)
        if drawn is None:
            continue
        board = drawn[0]
        if board.king(chess.BLACK) not in _EDGE:
            continue
        mates = [move for move in board.legal_moves if _after(board, move).is_checkmate()]
        if not mates:
            continue
        made.append(Problem(f"lone-king-{len(made) + 1:03d}", board.fen(),
                            line=(draws.choice(mates).uci(),), any_win=True,
                            prompt="white: checkmate in one move"))
    return made


def _castling_board(draws: Draws) -> chess.Board | None:
    """White's king on e1 and its rooks on a1 and h1, with the right to castle on both
    sides; most of its pawns in front of them, and now and then a white piece between the
    king and a rook; the black king and one to three black pieces elsewhere."""
    board = chess.Board(None)
    for square, kind in ((chess.E1, chess.KING), (chess.A1, chess.ROOK), (chess.H1, chess.ROOK)):
        board.set_piece_at(square, chess.Piece(kind, chess.WHITE))
    for file in range(8):
        if draws.below(3):
            board.set_piece_at(chess.square(file, 1), chess.Piece(chess.PAWN, chess.WHITE))
    if draws.below(3) == 0:
        between = draws.choice((chess.B1, chess.C1, chess.D1, chess.F1, chess.G1))
        kind = draws.choice((chess.KNIGHT, chess.BISHOP))
        board.set_piece_at(between, chess.Piece(kind, chess.WHITE))
    free = draws.shuffled([square for square in chess.SQUARES
                           if chess.square_rank(square) >= 2 and board.piece_at(square) is None])
    board.set_piece_at(next(square for square in free if chess.square_rank(square) >= 5),
                       chess.Piece(chess.KING, chess.BLACK))
    attackers = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.BISHOP, chess.KNIGHT)
    for square in [square for square in free if board.piece_at(square) is None][
            :1 + draws.below(3)]:
        board.set_piece_at(square, chess.Piece(draws.choice(attackers), chess.BLACK))
    board.castling_rights = chess.BB_A1 | chess.BB_H1
    if not board.is_valid() or board.is_game_over():
        return None
    return board


def _why_not_castle(board: chess.Board, kingside: bool) -> str:
    """What stops white castling on that side, as one word: ``between`` (a piece),
    ``check``, or ``attacked`` (a square the king crosses or lands on); ``""`` when it can."""
    crossed = (chess.F1, chess.G1) if kingside else (chess.D1, chess.C1)
    empty = (chess.F1, chess.G1) if kingside else (chess.B1, chess.C1, chess.D1)
    if any(board.piece_at(square) for square in empty):
        return "between"
    if board.is_check():
        return "check"
    if any(board.is_attacked_by(chess.BLACK, square) for square in crossed):
        return "attacked"
    return ""


def castlings(game: Game) -> list[Problem]:
    """White castles on the side named: kingside and queenside in turn."""
    draws, made = _draws("castle"), []
    while len(made) < EACH:
        kingside = len(made) % 2 == 0
        board = _castling_board(draws)
        if board is None:
            continue
        side = board.is_kingside_castling if kingside else board.is_queenside_castling
        castling = [move for move in board.legal_moves if side(move)]
        if not castling:
            continue
        made.append(Problem(
            f"castle-{len(made) + 1:03d}", board.fen(), line=(castling[0].uci(),),
            prompt=f"white: castle {'kingside' if kingside else 'queenside'}"))
    return made


def castling_judgements(game: Game, kingside: bool) -> list[Problem]:
    """"Can white castle kingside now?" (or queenside), yes and no in turn; the noes are a
    piece between, a check and an attacked square in turn."""
    judgement, what = (("castle_short", "castle-kingside") if kingside
                       else ("castle_long", "castle-queenside"))
    reasons = ("between", "check", "attacked")
    draws, made = _draws(what), []
    while len(made) < EACH:
        answer = len(made) % 2 == 0
        board = _castling_board(draws)
        if board is None or game.judge(game.decode(board.fen()), judgement) != answer:
            continue
        if not answer and _why_not_castle(board, kingside) != reasons[len(made) // 2 % 3]:
            continue
        made.append(Problem(f"{what}-{len(made) + 1:03d}", board.fen(), format="judge",
                            question=_question(game, judgement), answer=answer))
    return made


def _pawn_step(draws: Draws, two: bool, beside: bool) -> tuple[chess.Board, chess.Move] | None:
    """A board with black to move whose pawn steps to the fifth row, from two squares away
    when ``two`` and from one otherwise, and lands next to a white pawn of that row when
    ``beside`` (two files from it otherwise); and that step. Other pieces of either side
    stand elsewhere."""
    file = draws.below(8)
    near = [other for other in (file - 1, file + 1) if 0 <= other < 8]
    far = [other for other in (file - 2, file + 2) if 0 <= other < 8]
    start = chess.square(file, 6 if two else 5)
    fixed = {start: chess.Piece(chess.PAWN, chess.BLACK),
             chess.square(draws.choice(near if beside else far), 4):
                 chess.Piece(chess.PAWN, chess.WHITE)}
    empty = (chess.square(file, 4), chess.square(file, 5)) if two else (chess.square(file, 4),)
    pieces = [(chess.PAWN, draws.choice((chess.WHITE, chess.BLACK)))
              for _ in range(draws.below(3))]
    pieces += [(draws.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK)),
                draws.choice((chess.WHITE, chess.BLACK))) for _ in range(draws.below(2))]
    drawn = _placed(draws, pieces, white_to_move=False, fixed=fixed, kept_empty=empty)
    step = chess.Move(start, chess.square(file, 4))
    if drawn is None or step not in drawn[0].legal_moves:
        return None
    return drawn[0], step


def en_passant_captures(game: Game) -> list[Problem]:
    """White takes en passant the black pawn that has just moved two squares."""
    draws, made = _draws("en-passant"), []
    while len(made) < EACH:
        drawn = _pawn_step(draws, two=True, beside=True)
        if drawn is None:
            continue
        board, step = drawn
        after = _after(board, step)
        taking = [move for move in after.legal_moves if after.is_en_passant(move)]
        if not taking or after.is_check():
            continue
        made.append(Problem(f"en-passant-{len(made) + 1:03d}", board.fen(),
                            setup=(step.uci(),), line=(draws.choice(taking).uci(),),
                            prompt="white: take en passant"))
    return made


def en_passant_judgements(game: Game) -> list[Problem]:
    """"Can white take en passant now?" after black's last pawn move, yes and no in turn;
    the noes are a pawn that moved one square and one that moved two away from white's pawns,
    in turn."""
    draws, made = _draws("en-passant-judge"), []
    while len(made) < EACH:
        answer = len(made) % 2 == 0
        two, beside = (True, True) if answer else ((False, True), (True, False))[len(made) // 2
                                                                                % 2]
        drawn = _pawn_step(draws, two=two, beside=beside)
        if drawn is None:
            continue
        board, step = drawn
        after = _after(board, step)
        if after.is_check() or game.judge(game.decode(after.fen()), "en_passant") != answer:
            continue
        made.append(Problem(f"en-passant-judge-{len(made) + 1:03d}", board.fen(),
                            format="judge", setup=(step.uci(),),
                            question=_question(game, "en_passant"), answer=answer))
    return made


def promotions(game: Game) -> list[Problem]:
    """White promotes its pawn on the seventh row, to any piece; the line makes a queen of
    it on the square ahead."""
    draws, made = _draws("promotion"), []
    while len(made) < EACH:
        file = draws.below(8)
        pieces = [(draws.choice((chess.KNIGHT, chess.BISHOP, chess.ROOK)),
                   draws.choice((chess.WHITE, chess.BLACK))) for _ in range(draws.below(3))]
        drawn = _placed(draws, pieces,
                        fixed={chess.square(file, 6): chess.Piece(chess.PAWN, chess.WHITE)},
                        kept_empty=(chess.square(file, 7),))
        if drawn is None or drawn[0].is_check():
            continue
        board = drawn[0]
        line = chess.Move(chess.square(file, 6), chess.square(file, 7), chess.QUEEN)
        if line not in board.legal_moves:
            continue
        promoting = [move for move in board.legal_moves if move.promotion and move != line]
        made.append(Problem(f"promotion-{len(made) + 1:03d}", board.fen(), line=(line.uci(),),
                            accept=tuple(move.uci() for move in promoting),
                            prompt="white: promote the pawn"))
    return made


# ---- stage 3: material ------------------------------------------------------------------

def worths(game: Game) -> list[Problem]:
    """Which of two to four captures wins the most: none can be taken back, and one takes a
    piece worth more than the others."""
    draws, made = _draws("worth"), []
    while len(made) < EACH:
        white = [(draws.choice((chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)),
                  chess.WHITE) for _ in range(1 + draws.below(2))]
        black = [(kind, chess.BLACK) for kind in draws.shuffled(list(WORTH))[:2 + draws.below(3)]]
        drawn = _placed(draws, white + black)
        if drawn is None or drawn[0].is_check():
            continue
        board = drawn[0]
        taking = [move for move in board.legal_moves if board.is_capture(move)]
        if not 2 <= len(taking) <= 4 or not all(_is_safe(board, move) and not move.promotion
                                                for move in taking):
            continue
        worth = {move: WORTH[board.piece_type_at(move.to_square)] for move in taking}
        if list(worth.values()).count(max(worth.values())) != 1:
            continue
        offered = [Candidate(move.uci(), worth[move] == max(worth.values())) for move in taking]
        made.append(Problem(f"worth-{len(made) + 1:03d}", board.fen(), format="choice",
                            candidates=tuple(draws.shuffled(offered)),
                            prompt="white: which capture wins the most?"))
    return made


def counts(game: Game) -> list[Problem]:
    """"Does white have more material?", yes and no in turn; in half of each, the side with
    more pieces has less material, or no more."""
    draws, made = _draws("count"), []
    while len(made) < EACH:
        answer, misleading = len(made) % 2 == 0, len(made) // 2 % 2 == 1
        white = [draws.choice(list(WORTH)) for _ in range(2 + draws.below(5))]
        black = [draws.choice(list(WORTH)) for _ in range(2 + draws.below(5))]
        ahead = sum(map(WORTH.get, white)) - sum(map(WORTH.get, black))
        if not (1 <= ahead <= 3 if answer else -3 <= ahead <= 0):
            continue
        obvious = len(white) > len(black) if answer else len(white) < len(black)
        if len(white) == len(black) or obvious == misleading:
            continue
        drawn = _placed(draws, [(kind, chess.WHITE) for kind in white]
                        + [(kind, chess.BLACK) for kind in black])
        if drawn is None or drawn[0].is_check():
            continue
        made.append(Problem(f"count-{len(made) + 1:03d}", drawn[0].fen(), format="judge",
                            question="Does white have more material?", answer=answer))
    return made


def safe_captures(game: Game) -> list[Problem]:
    """Which of two to four captures is safe: one cannot be taken back, and each of the
    others can, with a piece worth more than the one it took."""
    draws, made = _draws("safe-capture"), []
    while len(made) < EACH:
        white = [(draws.choice((chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)),
                  chess.WHITE) for _ in range(2)]
        black = [(draws.choice((chess.PAWN, chess.PAWN, chess.KNIGHT, chess.BISHOP,
                                chess.ROOK)), chess.BLACK) for _ in range(2 + draws.below(3))]
        drawn = _placed(draws, white + black)
        if drawn is None or drawn[0].is_check():
            continue
        board = drawn[0]
        taking = [move for move in board.legal_moves if board.is_capture(move)]
        if not 2 <= len(taking) <= 4 or any(move.promotion for move in taking):
            continue
        safe = [move for move in taking if _is_safe(board, move)]
        losing = all(WORTH.get(board.piece_type_at(move.from_square), 0)
                     > WORTH[board.piece_type_at(move.to_square)]
                     for move in taking if move not in safe)
        if len(safe) != 1 or not losing:
            continue
        offered = [Candidate(move.uci(), move in safe) for move in taking]
        made.append(Problem(f"safe-capture-{len(made) + 1:03d}", board.fen(),
                            format="choice", candidates=tuple(draws.shuffled(offered)),
                            prompt="white: which capture is safe?"))
    return made


# ---- the pack --------------------------------------------------------------------------

def kinds() -> list[tuple[str, str, Callable[[Game], list[Problem]]]]:
    """Each kind of problem in the pack's order: the category that teaches it, the kind's
    name in the problems' labels, and what makes its problems."""
    pieces = [(f"pieces.{NAMES[kind]}", label, partial(maker, kind=kind))
              for kind in (chess.ROOK, chess.BISHOP, chess.QUEEN, chess.KING, chess.KNIGHT,
                           chess.PAWN)
              for label, maker in (("move", piece_moves), ("reach", piece_reaches))]
    return [
        *pieces, ("pieces.capture", "capture", captures),
        ("rules.check", "check", checks), ("rules.checkmate", "checkmate", checkmates),
        ("rules.stalemate", "stalemate", stalemates),
        ("mate.lone-king", "mate", lone_king_mates),
        ("rules.castling", "castle", castlings),
        ("rules.castling", "kingside", partial(castling_judgements, kingside=True)),
        ("rules.castling", "queenside", partial(castling_judgements, kingside=False)),
        ("rules.en-passant", "take", en_passant_captures),
        ("rules.en-passant", "judge", en_passant_judgements),
        ("rules.promotion", "promote", promotions),
        ("material.worth", "worth", worths), ("material.count", "count", counts),
        ("material.safe-capture", "safe", safe_captures),
    ]


def pack() -> list[Problem]:
    """Every problem of the pack, in its order, each with its category, its stage, its kind
    and its pool (``labels``), what a design may match it on (``covariates``), and where it
    comes from.

    :raises ValueError: a problem does not fit the rules of chess.
    """
    game = make_game("chess")
    stages = {category.id: category.stage for category in categories_of(game)}
    made = []
    for category, kind, maker in kinds():
        for problem in maker(game):
            labelled = replace(
                problem, covariates=game.features(asked_in(game, problem)),
                labels={"category": category, "stage": stages[category], "kind": kind,
                        "pool": pool_of(problem.id)},
                provenance=PROVENANCE)
            check(game, labelled)
            made.append(labelled)
    return made


def write(folder: Path = _FOLDER) -> Path:
    """Write the pack to ``folder``, and return its file."""
    header = {"title": "The rules of chess and what the pieces are worth, made from the rules",
              "game": "chess", "licence": "CC0-1.0", "author": "the boardgames-gym authors",
              "generator": "python -m boardgames_gym.games.chess.basics", "seed": SEED}
    path = folder / "basics.jsonl.gz"
    save(path, pack(), header)
    return path


if __name__ == "__main__":
    if len(sys.argv) != 1:
        sys.exit("usage: python -m boardgames_gym.games.chess.basics")
    print(write())
