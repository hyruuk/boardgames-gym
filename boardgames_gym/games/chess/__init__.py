"""Chess, by the rules of python-chess.

A state as text is its FEN (``rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1``).
A move is in UCI notation: the square a piece leaves and the one it goes to (``e2e4``), with
the piece a pawn becomes when it promotes (``e7e8q``); castling is the king's move (``e1g1``).

A game ends by checkmate or stalemate, when neither side can mate, and, with ``draws`` as
``automatic``, when a position has come three times or fifty moves have passed without a
capture or a pawn move (as on Lichess; ``strict`` waits for five times and seventy-five
moves, which end a game whoever claims).

A FEN does not say which positions came before it, so a game that starts from a FEN counts
repetitions from there. The pieces are RhosGFX's, in the public domain (CC0 1.0).
"""

from __future__ import annotations

from dataclasses import dataclass

import chess

from boardgames_gym.bots.generic import MctsBot
from boardgames_gym.game import Board, Cell, Choice, Game, Result, register_env, register_game
from boardgames_gym.games.chess.adaptive import Adaptive
from boardgames_gym.games.chess.stockfish import Stockfish

#: What a pawn may become, by the letter UCI gives it and the name of its choice.
_PROMOTIONS = {"q": "queen", "r": "rook", "b": "bishop", "n": "knight"}
#: How python-chess names the ways a game ends, in the words shown and logged.
_REASONS = {"checkmate": "checkmate", "stalemate": "stalemate",
            "insufficient_material": "no side can mate", "seventyfive_moves": "75 moves",
            "fivefold_repetition": "five times the same position",
            "fifty_moves": "50 moves", "threefold_repetition": "three times the same position"}
#: A pawn's worth, and the other pieces' in pawns.
_WORTH = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.0, chess.ROOK: 5.0,
          chess.QUEEN: 9.0, chess.KING: 0.0}


def _mcts(game: Game, playouts: int = 50, plies: int = 8) -> MctsBot:
    """``mcts`` for chess. A game of chess played out at random is long, and a draw nearly
    every time; so each is played for ``plies`` moves, and the pieces left say how it
    stands."""
    return MctsBot(game, playouts, plies)


@dataclass(frozen=True)
class State:
    """:ivar board: python-chess's board, with the moves played on it. It is never changed:
        a move is played on a copy.
    :ivar text: its FEN.
    :ivar moves: its legal moves, in UCI notation.
    :ivar result: how the game ended, or None while it is played."""

    board: chess.Board
    text: str
    moves: tuple[str, ...]
    result: Result | None


@register_game
class Chess(Game):
    """:param fen: the position a game starts from; the usual one when None.
    :param chess960_index: the number of a Chess960 start, 0 to 959, in place of ``fen``;
        castling then follows Chess960's rules.
    :param draws: ``automatic`` or ``strict`` (see the module).
    :raises ValueError: ``fen`` is no legal position, both a ``fen`` and an index are given,
        or an option is out of range."""

    name = "chess"
    player_names = ("white", "black")
    piece_codes = {f"{colour}{piece}": f"sprite:{colour}{piece}"
                   for colour in "wb" for piece in "KQRBNP"}
    sprites = "assets/rhosgfx"
    max_plies = 12_000
    menu = {"draws": ("automatic", "strict")}
    bots = {"mcts": _mcts, "stockfish": Stockfish, "adaptive": Adaptive}
    opponents = ("random", "greedy", "alphabeta?depth=2", "stockfish?elo=400",
                 "stockfish?elo=800", "stockfish?elo=1200", "stockfish?elo=1600",
                 "stockfish?elo=2000", "stockfish?elo=2400", "stockfish?elo=2800", "adaptive")
    #: Twenty steps of 100 Elo, from a player who hangs every piece to a strong club player.
    staircase = tuple(f"stockfish?elo={elo}" for elo in range(100, 2001, 100))
    judgements = {"mate_in_1": "Can {side} give checkmate with one move?",
                  "check": "Is {side} in check?",
                  "checkmate": "Is {side} checkmated?",
                  "stalemate": "Is it stalemate, with {side} to move?",
                  "castle_short": "Can {side} castle kingside now?",
                  "castle_long": "Can {side} castle queenside now?",
                  "en_passant": "Can {side} take en passant now?"}

    def __init__(self, fen: str | None = None, chess960_index: int | None = None,
                 draws: str = "automatic") -> None:
        if draws not in ("automatic", "strict"):
            raise ValueError(f"chess draws {draws!r}: 'automatic' or 'strict'")
        if fen is not None and chess960_index is not None:
            raise ValueError("chess: a fen or a chess960_index, not both")
        if chess960_index is not None and (isinstance(chess960_index, bool) or not isinstance(
                chess960_index, int) or not 0 <= chess960_index <= 959):
            raise ValueError(f"chess chess960_index {chess960_index!r}: a whole number from 0 "
                             f"to 959")
        self.fen, self.chess960_index, self.draws = fen, chess960_index, draws
        self._start = self.decode(fen).text if fen is not None else None

    def describe(self) -> dict:
        return {"fen": self.fen, "chess960_index": self.chess960_index, "draws": self.draws}

    def _state(self, board: chess.Board) -> State:
        """A state of ``board``, with what is asked of it again and again worked out once."""
        outcome = board.outcome()
        result = None
        if outcome is not None:
            winner = None if outcome.winner is None else int(not outcome.winner)
            result = Result(winner, _REASONS[outcome.termination.name.lower()])
        elif self.draws == "automatic":
            # The position as it stands, not one a player could reach and claim.
            if board.is_repetition(3):
                result = Result(None, _REASONS["threefold_repetition"])
            elif board.is_fifty_moves():
                result = Result(None, _REASONS["fifty_moves"])
        moves = () if result else tuple(move.uci() for move in board.legal_moves)
        return State(board, board.fen(), moves, result)

    def initial(self) -> State:
        if self._start is not None:
            return self.decode(self._start)
        if self.chess960_index is not None:
            return self._state(chess.Board.from_chess960_pos(self.chess960_index))
        return self._state(chess.Board())

    def encode(self, state: State) -> str:
        return state.text

    def decode(self, text: str) -> State:
        try:
            board = chess.Board(text, chess960=self.chess960_index is not None)
        except (ValueError, TypeError, AttributeError) as error:
            raise ValueError(f"chess: {text!r} is no FEN: {error}") from None
        if not board.is_valid():
            raise ValueError(f"chess: {text!r} is no legal position: {board.status()!r}")
        return self._state(board)

    def to_move(self, state: State) -> int | None:
        return None if state.result else int(not state.board.turn)

    def legal_moves(self, state: State) -> list[str]:
        return list(state.moves)

    def apply(self, state: State, move: str) -> State:
        if move not in state.moves:
            raise ValueError(f"chess: {move!r} is not a move in {state.text!r}")
        board = state.board.copy()
        board.push_uci(move)
        return self._state(board)

    def result(self, state: State) -> Result | None:
        return state.result

    def picks(self, state: State, move: str) -> tuple[str, ...]:
        """The square the piece leaves, the square it goes to, and what a pawn becomes."""
        if len(move) == 5:
            return (move[:2], move[2:4], _PROMOTIONS[move[4]])
        return (move[:2], move[2:4])

    def board(self) -> Board:
        cells = tuple(Cell(chess.square_name(chess.square(file, rank)), file, 7 - rank)
                      for rank in range(7, -1, -1) for file in range(8))
        choices = tuple(Choice(name, name) for name in _PROMOTIONS.values())
        return Board(cells=cells, choices=choices, style="squares", flip_for=(1,))

    def pieces(self, state: State) -> dict[str, str]:
        standing = {}
        for square in chess.SQUARES:
            piece = state.board.piece_at(square)
            if piece is not None:
                standing[chess.square_name(square)] = (
                    ("w" if piece.color else "b") + piece.symbol().upper())
        return standing

    def move_label(self, state: State, move: str) -> str:
        """The move as players write it (``Nf3``, ``exd5``, ``O-O``)."""
        return state.board.san(chess.Move.from_uci(move))

    def evaluate(self, state: State, player: int) -> float:
        """The pieces ``player`` has more than the other side, in pawns."""
        colour = player == 0
        return sum(worth * (len(state.board.pieces(piece, colour))
                            - len(state.board.pieces(piece, not colour)))
                   for piece, worth in _WORTH.items())

    def judge(self, state: State, judgement: str) -> bool:
        """The answer of the rules: whether the side to move is in check, checkmated,
        stalemated; whether it can castle on a side, or take en passant, with its next move;
        whether one of its moves gives checkmate."""
        board = state.board
        plain = {"check": board.is_check, "checkmate": board.is_checkmate,
                 "stalemate": board.is_stalemate, "en_passant": board.has_legal_en_passant}
        if judgement in plain:
            return plain[judgement]()
        if judgement in ("castle_short", "castle_long"):
            side = (board.is_kingside_castling if judgement == "castle_short"
                    else board.is_queenside_castling)
            return any(side(move) for move in board.legal_moves)
        if judgement != "mate_in_1":
            return super().judge(state, judgement)
        trial = board.copy(stack=False)
        for move in board.legal_moves:
            if board.gives_check(move):
                trial.push(move)
                mate = trial.is_checkmate()
                trial.pop()
                if mate:
                    return True
        return False

    def features(self, state: State) -> dict[str, int | float]:
        """What a trial design may match positions on: the pieces on the board, the legal
        moves, the pieces the side to move has more than the other in pawns, whether it is
        white's move, and whether the side to move is in check."""
        board = state.board
        return {"pieces": len(board.piece_map()), "legal": len(state.moves),
                "material": self.evaluate(state, int(not board.turn)),
                "white": int(board.turn), "check": int(board.is_check())}


register_env("Chess-v0", "chess")
