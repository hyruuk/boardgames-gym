"""The pack ``basics``: the problems that chess makes from its rules, for the first stages of
a course. Each answer is worked out here again with python-chess, apart from the generator."""

from collections import Counter

import chess
import pytest

from boardgames_gym.game import make_game
from boardgames_gym.games.chess import basics
from boardgames_gym.games.chess.problems import pool_of
from boardgames_gym.problems.categories import categories_of
from boardgames_gym.problems.files import load, packs_for, shipped

GAME = make_game("chess")
PACK = packs_for(GAME)["basics"]
KINDS: dict[tuple[str, str], list] = {}
for one in PACK.problems:
    KINDS.setdefault((one.labels["category"], one.labels["kind"]), []).append(one)
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
PIECES = {name: kind for kind, name in basics.NAMES.items()}


def board_of(problem) -> chess.Board:
    """The board the participant answers on: after the problem's setup."""
    board = chess.Board(problem.position)
    for move in problem.setup:
        board.push_uci(move)
    return board


def after(board: chess.Board, move: str) -> chess.Board:
    played = board.copy()
    played.push_uci(move)
    return played


def taken_back(board: chess.Board, move: str) -> bool:
    """Whether the other side can take on the square that ``move`` goes to."""
    square = chess.Move.from_uci(move).to_square
    return any(answer.to_square == square for answer in after(board, move).legal_moves)


def test_the_pack_has_each_kind_of_each_category_of_the_rules_in_the_pools():
    categories = {category.id: category for category in categories_of(GAME)}
    of_the_rules = {name for name, category in categories.items()
                    if "themes" not in category.found}
    assert {category for category, _ in KINDS} == of_the_rules
    assert len(KINDS) == 26 and all(len(problems) == basics.EACH for problems in KINDS.values())
    assert (PACK.header["licence"], PACK.header["game"]) == ("CC0-1.0", "chess")
    for problem in PACK.problems:
        assert problem.labels["stage"] == categories[problem.labels["category"]].stage
        assert problem.labels["pool"] == pool_of(problem.id)
        assert problem.provenance == basics.PROVENANCE
    pools = Counter(problem.labels["pool"] for problem in PACK.problems)
    assert 0.45 < pools["test"] / len(PACK.problems) < 0.55 and pools["teach"] > 300


def test_white_is_to_move_and_each_problem_asks_about_white():
    for problem in PACK.problems:
        assert board_of(problem).turn == chess.WHITE, problem.id
        words = problem.question if problem.format == "judge" else problem.prompt
        assert "white" in words, problem.id


def test_each_kind_of_judgement_has_as_many_yes_as_no():
    for problems in KINDS.values():
        if problems[0].format == "judge":
            assert Counter(problem.answer for problem in problems) == {
                True: basics.EACH // 2, False: basics.EACH // 2}


@pytest.mark.parametrize("name", list(PIECES))
def test_a_piece_goes_to_the_marked_square_that_no_other_move_reaches(name):
    for problem in KINDS[(f"pieces.{name}", "move")]:
        board, move = board_of(problem), chess.Move.from_uci(problem.line[0])
        target = chess.parse_square(problem.marks[0])
        assert board.piece_at(move.from_square) == chess.Piece(PIECES[name], chess.WHITE)
        assert len(board.pieces(PIECES[name], chess.WHITE)) == 1
        assert move.to_square == target and board.piece_at(target) is None
        assert [other for other in board.legal_moves if other.to_square == target] == [move]


@pytest.mark.parametrize("name", list(PIECES))
def test_whether_a_piece_can_go_to_the_marked_square_is_what_the_rules_say(name):
    for problem in KINDS[(f"pieces.{name}", "reach")]:
        board, target = board_of(problem), chess.parse_square(problem.marks[0])
        own = next(iter(board.pieces(PIECES[name], chess.WHITE)))
        assert len(board.pieces(PIECES[name], chess.WHITE)) == 1
        assert board.piece_at(target) is None and not board.is_check()
        assert problem.answer == any(move.from_square == own and move.to_square == target
                                     for move in board.legal_moves)
        assert problem.question == f"Can the white {name} go to the marked square?"


def test_a_capture_takes_the_one_piece_that_can_be_taken_and_nothing_guards():
    for problem in KINDS[("pieces.capture", "capture")]:
        board = board_of(problem)
        assert [move.uci() for move in board.legal_moves if board.is_capture(move)] == list(
            problem.line)
        assert not taken_back(board, problem.line[0])


def looks_like_check(board: chess.Board) -> bool:
    """Whether a black piece stands where it could attack the white king: on its line for a
    rook, a bishop or a queen, near it for a knight, in front of it for a pawn."""
    king = board.king(chess.WHITE)
    for square, piece in board.piece_map().items():
        across = abs(chess.square_file(square) - chess.square_file(king))
        up = chess.square_rank(square) - chess.square_rank(king)
        kind = piece.piece_type if piece.color == chess.BLACK else None
        straight, diagonal = across == 0 or up == 0, across == abs(up)
        if ((kind in (chess.ROOK, chess.QUEEN) and straight)
                or (kind in (chess.BISHOP, chess.QUEEN) and diagonal)
                or (kind == chess.KNIGHT and max(across, abs(up)) <= 2)
                or (kind == chess.PAWN and (across, up) == (0, 1))):
            return True
    return False


def test_check_checkmate_and_stalemate_are_what_python_chess_says():
    for problem in KINDS[("rules.check", "check")]:
        board = board_of(problem)
        assert problem.answer == board.is_check() and not board.is_checkmate()
        assert problem.answer or looks_like_check(board), problem.id
    for problem in KINDS[("rules.checkmate", "checkmate")]:
        board = board_of(problem)
        assert len(problem.setup) == 1 and board.is_check()
        assert problem.answer == board.is_checkmate()
        assert problem.answer or 1 <= board.legal_moves.count() <= 3
    for problem in KINDS[("rules.stalemate", "stalemate")]:
        board = board_of(problem)
        assert len(problem.setup) == 1 and not board.is_check()
        assert problem.answer == board.is_stalemate()
        assert problem.answer or 1 <= board.legal_moves.count() <= 2


def test_a_lone_king_is_mated_with_a_queen_or_rooks_and_any_mate_is_right():
    for problem in KINDS[("mate.lone-king", "mate")]:
        board = board_of(problem)
        white = sorted(piece.piece_type for piece in board.piece_map().values()
                       if piece.color == chess.WHITE and piece.piece_type != chess.KING)
        black = [piece for piece in board.piece_map().values() if piece.color == chess.BLACK]
        assert white in ([chess.QUEEN], [chess.ROOK], [chess.ROOK, chess.ROOK])
        assert black == [chess.Piece(chess.KING, chess.BLACK)] and problem.any_win
        assert after(board, problem.line[0]).is_checkmate()


def test_castling_is_played_on_the_side_named_and_judged_with_the_king_and_rooks_at_home():
    for problem in KINDS[("rules.castling", "castle")]:
        board, move = board_of(problem), chess.Move.from_uci(problem.line[0])
        side = "kingside" if board.is_kingside_castling(move) else "queenside"
        assert board.is_castling(move) and problem.prompt == f"white: castle {side}"
    for kind, side in (("kingside", chess.Board.is_kingside_castling),
                       ("queenside", chess.Board.is_queenside_castling)):
        reasons = Counter()
        for problem in KINDS[("rules.castling", kind)]:
            board = board_of(problem)
            assert board.castling_rights == chess.BB_A1 | chess.BB_H1
            assert board.king(chess.WHITE) == chess.E1
            assert problem.answer == any(side(board, move) for move in board.legal_moves)
            if not problem.answer:
                between = (chess.F1, chess.G1) if kind == "kingside" else (
                    chess.B1, chess.C1, chess.D1)
                reasons["between" if any(map(board.piece_at, between)) else
                        "check" if board.is_check() else "attacked"] += 1
        assert reasons == {"between": 16, "check": 16, "attacked": 16}, kind


def test_en_passant_is_taken_after_a_pawn_moved_two_squares_and_judged_after_its_move():
    for problem in KINDS[("rules.en-passant", "take")]:
        board, step = chess.Board(problem.position), chess.Move.from_uci(problem.setup[0])
        assert board.piece_type_at(step.from_square) == chess.PAWN
        assert chess.square_rank(step.from_square) - chess.square_rank(step.to_square) == 2
        board.push(step)
        assert board.is_en_passant(chess.Move.from_uci(problem.line[0]))
    steps = Counter()
    for problem in KINDS[("rules.en-passant", "judge")]:
        board, step = chess.Board(problem.position), chess.Move.from_uci(problem.setup[0])
        assert board.piece_type_at(step.from_square) == chess.PAWN
        steps[(problem.answer, chess.square_rank(step.from_square)
               - chess.square_rank(step.to_square))] += 1
        assert problem.answer == board_of(problem).has_legal_en_passant()
    assert steps == {(True, 2): 48, (False, 1): 24, (False, 2): 24}


def test_a_pawn_on_the_seventh_row_is_promoted_to_any_piece():
    for problem in KINDS[("rules.promotion", "promote")]:
        board = board_of(problem)
        promoting = sorted(move.uci() for move in board.legal_moves if move.promotion)
        assert sorted((*problem.line, *problem.accept)) == promoting
        assert problem.line[0].endswith("q")


def test_the_capture_that_wins_the_most_takes_the_piece_worth_most_and_none_is_taken_back():
    for problem in KINDS[("material.worth", "worth")]:
        board = board_of(problem)
        taking = sorted(move.uci() for move in board.legal_moves if board.is_capture(move))
        assert sorted(candidate.move for candidate in problem.candidates) == taking
        assert not any(taken_back(board, move) for move in taking)
        worth = {move: WORTH[board.piece_type_at(chess.parse_square(move[2:4]))]
                 for move in taking}
        best = [candidate.move for candidate in problem.candidates if candidate.correct]
        assert [move for move in taking if worth[move] == max(worth.values())] == best


def test_one_capture_is_safe_and_each_other_loses_material():
    for problem in KINDS[("material.safe-capture", "safe")]:
        board = board_of(problem)
        taking = sorted(move.uci() for move in board.legal_moves if board.is_capture(move))
        assert sorted(candidate.move for candidate in problem.candidates) == taking
        for candidate in problem.candidates:
            assert candidate.correct != taken_back(board, candidate.move)
            if not candidate.correct:
                move = chess.Move.from_uci(candidate.move)
                assert (WORTH[board.piece_type_at(move.from_square)]
                        > WORTH[board.piece_type_at(move.to_square)])


def test_material_is_counted_without_the_kings_and_the_number_of_pieces_misleads_half_the_time():
    misleading = 0
    for problem in KINDS[("material.count", "count")]:
        board = board_of(problem)
        def worth(colour):
            return sum(WORTH.get(piece.piece_type, 0) for piece in board.piece_map().values()
                       if piece.color == colour)
        def pieces(colour):
            return sum(piece.color == colour for piece in board.piece_map().values())
        ahead = worth(chess.WHITE) - worth(chess.BLACK)
        assert problem.answer == (ahead > 0) and -3 <= ahead <= 3
        misleading += (pieces(chess.WHITE) > pieces(chess.BLACK)) != problem.answer
    assert misleading == basics.EACH // 2


def test_the_new_judgements_answer_by_the_rules():
    def judged(fen, judgement):
        return GAME.judge(GAME.decode(fen), judgement)

    mated = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    assert judged(mated, "checkmate") and judged(mated, "check")
    assert not judged(mated, "stalemate") and not judged(mated, "castle_short")
    stuck = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    assert judged(stuck, "stalemate") and not judged(stuck, "checkmate")
    open_files = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    assert judged(open_files, "castle_short") and judged(open_files, "castle_long")
    f_file_attacked = "r3kr2/8/8/8/8/8/8/R3K2R w KQq - 0 1"
    assert not judged(f_file_attacked, "castle_short") and judged(f_file_attacked, "castle_long")
    assert judged("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "en_passant")
    assert not judged("4k3/8/8/3pP3/8/8/8/4K3 w - - 0 1", "en_passant")
    start = GAME.initial()
    assert not any(GAME.judge(start, name) for name in GAME.judgements)
    assert GAME.judgements["stalemate"].format(side="white") == (
        "Is it stalemate, with white to move?")


def test_the_shipped_pack_is_what_the_generator_writes(tmp_path):
    written = basics.write(tmp_path)
    # The hash of what a file holds: the same however its bytes were compressed.
    assert load(written).sha256 == load(shipped(GAME)["basics"]).sha256
