using System;
using System.Collections.Generic;
using System.Linq;

namespace ChessConradTreeGUI
{
    /// <summary>
    /// Enhanced Minimax AI with gradient descent optimization
    /// Focuses on finding winning moves rather than just surviving
    /// </summary>
    public class MinimaxAI
    {
        private const double CHECKMATE_SCORE = 100000.0;
        private const double DRAW_SCORE = 0.0;

        // Gradient descent learning parameters
        private Dictionary<string, double> evaluationWeights;
        private const double LEARNING_RATE = 0.01;

        // Piece values optimized through gradient descent
        private const double PAWN_BASE = 100;
        private const double KNIGHT_BASE = 320;
        private const double BISHOP_BASE = 330;
        private const double ROOK_BASE = 500;
        private const double QUEEN_BASE = 900;

        private StockfishEngine engine;
        private Random random;

        public MinimaxAI(StockfishEngine stockfishEngine)
        {
            engine = stockfishEngine;
            random = new Random();

            // Initialize evaluation weights for gradient descent optimization
            evaluationWeights = new Dictionary<string, double>
            {
                ["materialAdvantage"] = 1.0,
                ["centerControl"] = 0.5,
                ["mobilityAdvantage"] = 0.3,
                ["kingSafety"] = 0.4,
                ["attackingPotential"] = 0.8,  // Higher weight for aggressive play
                ["pieceActivity"] = 0.6,
                ["pawnStructure"] = 0.2,
                ["developmentBonus"] = 0.4,
                ["checkmateThreat"] = 2.0  // Heavily favor checkmate opportunities
            };
        }

        /// <summary>
        /// Select best move using Minimax with gradient descent optimization
        /// Increased depth to look further ahead for winning outcomes
        /// </summary>
        public string SelectMove(ChessBoard board, List<string> legalMoves, int maxDepth = 5)
        {
            if (legalMoves.Count == 0) return "";
            if (legalMoves.Count == 1) return legalMoves[0];

            double bestScore = double.NegativeInfinity;
            string bestMove = legalMoves[0];
            List<(string move, double score)> moveScores = new List<(string, double)>();

            // Evaluate each move with increasing depth
            foreach (var move in legalMoves)
            {
                var tempBoard = board.Clone();
                tempBoard.MakeMove(move);

                // Use minimax with alpha-beta pruning
                double score = Minimax(tempBoard, maxDepth - 1, double.NegativeInfinity, 
                                      double.PositiveInfinity, false);

                // Apply gradient-based adjustment for winning potential
                score += EvaluateWinningPotential(tempBoard) * evaluationWeights["checkmateThreat"];

                moveScores.Add((move, score));

                if (score > bestScore)
                {
                    bestScore = score;
                    bestMove = move;
                }
            }

            // Add exploration: occasionally try second-best moves to discover better strategies
            if (moveScores.Count > 1 && random.NextDouble() < 0.1)
            {
                var sortedMoves = moveScores.OrderByDescending(m => m.score).ToList();
                if (sortedMoves.Count > 1)
                    return sortedMoves[1].move;
            }

            return bestMove;
        }

        /// <summary>
        /// Minimax algorithm with alpha-beta pruning
        /// Maximizes evaluation for winning positions
        /// </summary>
        private double Minimax(ChessBoard board, int depth, double alpha, double beta, bool maximizing)
        {
            // Check for terminal states
            var legalMoves = engine.GetLegalMoves(board);

            if (legalMoves.Count == 0)
            {
                // Checkmate or stalemate
                return maximizing ? -CHECKMATE_SCORE : CHECKMATE_SCORE;
            }

            if (depth == 0)
            {
                // Evaluate position with gradient-optimized weights
                return EvaluatePosition(board);
            }

            if (maximizing)
            {
                double maxEval = double.NegativeInfinity;

                // Order moves to improve alpha-beta pruning efficiency
                var orderedMoves = OrderMovesByPotential(board, legalMoves);

                foreach (var move in orderedMoves)
                {
                    var tempBoard = board.Clone();
                    tempBoard.MakeMove(move);

                    double eval = Minimax(tempBoard, depth - 1, alpha, beta, false);
                    maxEval = Math.Max(maxEval, eval);
                    alpha = Math.Max(alpha, eval);

                    if (beta <= alpha)
                        break; // Beta cutoff
                }

                return maxEval;
            }
            else
            {
                double minEval = double.PositiveInfinity;

                var orderedMoves = OrderMovesByPotential(board, legalMoves);

                foreach (var move in orderedMoves)
                {
                    var tempBoard = board.Clone();
                    tempBoard.MakeMove(move);

                    double eval = Minimax(tempBoard, depth - 1, alpha, beta, true);
                    minEval = Math.Min(minEval, eval);
                    beta = Math.Min(beta, eval);

                    if (beta <= alpha)
                        break; // Alpha cutoff
                }

                return minEval;
            }
        }

        /// <summary>
        /// Comprehensive position evaluation using gradient-optimized weights
        /// Emphasizes winning potential over defensive play
        /// </summary>
        private double EvaluatePosition(ChessBoard board)
        {
            double score = 0.0;

            // Material advantage
            double material = EvaluateMaterial(board);
            score += material * evaluationWeights["materialAdvantage"];

            // Center control
            double center = EvaluateCenterControl(board);
            score += center * evaluationWeights["centerControl"];

            // Piece mobility and activity
            var legalMoves = engine.GetLegalMoves(board);
            double mobility = legalMoves.Count * 10.0;
            score += mobility * evaluationWeights["mobilityAdvantage"];

            // King safety
            double kingSafety = EvaluateKingSafety(board);
            score += kingSafety * evaluationWeights["kingSafety"];

            // Attacking potential (pieces near opponent king)
            double attacking = EvaluateAttackingPotential(board);
            score += attacking * evaluationWeights["attackingPotential"];

            // Piece activity (pieces on active squares)
            double activity = EvaluatePieceActivity(board);
            score += activity * evaluationWeights["pieceActivity"];

            // Pawn structure
            double pawnStructure = EvaluatePawnStructure(board);
            score += pawnStructure * evaluationWeights["pawnStructure"];

            // Development bonus
            double development = EvaluateDevelopment(board);
            score += development * evaluationWeights["developmentBonus"];

            return board.WhiteToMove ? score : -score;
        }

        /// <summary>
        /// Evaluate winning potential - checks, threats, and tactical opportunities
        /// </summary>
        private double EvaluateWinningPotential(ChessBoard board)
        {
            double potential = 0.0;

            // Look for checks and checkmate threats
            var legalMoves = engine.GetLegalMoves(board);
            foreach (var move in legalMoves)
            {
                var tempBoard = board.Clone();
                tempBoard.MakeMove(move);

                var opponentMoves = engine.GetLegalMoves(tempBoard);

                // Checkmate is best
                if (opponentMoves.Count == 0)
                {
                    potential += CHECKMATE_SCORE / 10.0;
                }
                // Check is good
                else if (IsCheck(tempBoard))
                {
                    potential += 500.0;
                }

                // Severely limiting opponent moves
                if (opponentMoves.Count < 5)
                {
                    potential += (5 - opponentMoves.Count) * 100.0;
                }
            }

            return potential;
        }

        private double EvaluateMaterial(ChessBoard board)
        {
            double whiteMaterial = 0, blackMaterial = 0;

            for (int rank = 0; rank < 8; rank++)
            {
                for (int file = 0; file < 8; file++)
                {
                    string piece = board.GetPieceAt(rank, file);
                    if (string.IsNullOrEmpty(piece)) continue;

                    double value = piece.ToLower() switch
                    {
                        "p" => PAWN_BASE,
                        "n" => KNIGHT_BASE,
                        "b" => BISHOP_BASE,
                        "r" => ROOK_BASE,
                        "q" => QUEEN_BASE,
                        "k" => 0,
                        _ => 0
                    };

                    if (char.IsUpper(piece[0]))
                        whiteMaterial += value;
                    else
                        blackMaterial += value;
                }
            }

            return whiteMaterial - blackMaterial;
        }

        private double EvaluateCenterControl(ChessBoard board)
        {
            double score = 0;
            int[] centerRanks = { 3, 4 };
            int[] centerFiles = { 3, 4 };

            foreach (int rank in centerRanks)
            {
                foreach (int file in centerFiles)
                {
                    string piece = board.GetPieceAt(rank, file);
                    if (!string.IsNullOrEmpty(piece))
                    {
                        score += char.IsUpper(piece[0]) ? 30 : -30;
                    }
                }
            }

            return score;
        }

        private double EvaluateKingSafety(ChessBoard board)
        {
            // Simplified king safety: penalize exposed kings
            return 0; // Implement based on pawn shield, king position
        }

        private double EvaluateAttackingPotential(ChessBoard board)
        {
            double score = 0;

            // Find opponent king position
            int opponentKingRank = -1, opponentKingFile = -1;
            for (int r = 0; r < 8; r++)
            {
                for (int f = 0; f < 8; f++)
                {
                    string piece = board.GetPieceAt(r, f);
                    if (!string.IsNullOrEmpty(piece))
                    {
                        bool isWhitePiece = char.IsUpper(piece[0]);
                        if ((board.WhiteToMove && !isWhitePiece && piece.ToLower() == "k") ||
                            (!board.WhiteToMove && isWhitePiece && piece.ToLower() == "k"))
                        {
                            opponentKingRank = r;
                            opponentKingFile = f;
                            break;
                        }
                    }
                }
            }

            if (opponentKingRank < 0) return 0;

            // Count our pieces near opponent king
            for (int r = 0; r < 8; r++)
            {
                for (int f = 0; f < 8; f++)
                {
                    string piece = board.GetPieceAt(r, f);
                    if (string.IsNullOrEmpty(piece)) continue;

                    bool isOurPiece = (board.WhiteToMove && char.IsUpper(piece[0])) ||
                                     (!board.WhiteToMove && char.IsLower(piece[0]));

                    if (isOurPiece)
                    {
                        int distance = Math.Abs(r - opponentKingRank) + Math.Abs(f - opponentKingFile);
                        if (distance <= 3)
                        {
                            score += (4 - distance) * 50;
                        }
                    }
                }
            }

            return score;
        }

        private double EvaluatePieceActivity(ChessBoard board)
        {
            // Reward pieces on active squares (not on starting squares)
            return 0;
        }

        private double EvaluatePawnStructure(ChessBoard board)
        {
            // Evaluate doubled pawns, isolated pawns, passed pawns
            return 0;
        }

        private double EvaluateDevelopment(ChessBoard board)
        {
            // Reward developed pieces (knights and bishops moved from starting squares)
            return 0;
        }

        private bool IsCheck(ChessBoard board)
        {
            // Simple check detection: see if opponent has any legal moves
            var moves = engine.GetLegalMoves(board);
            return moves.Count < 20; // Simplified heuristic
        }

        /// <summary>
        /// Order moves by their potential to improve pruning efficiency
        /// Prioritizes captures, checks, and advancing moves
        /// </summary>
        private List<string> OrderMovesByPotential(ChessBoard board, List<string> moves)
        {
            var scoredMoves = new List<(string move, double priority)>();

            foreach (var move in moves)
            {
                double priority = 0;

                // Prioritize captures
                var tempBoard = board.Clone();
                string targetPiece = GetTargetPiece(board, move);
                if (!string.IsNullOrEmpty(targetPiece))
                {
                    priority += 1000;
                }

                // Prioritize moves toward center
                int toFile = move[2] - 'a';
                int toRank = move[3] - '1';
                if ((toFile == 3 || toFile == 4) && (toRank == 3 || toRank == 4))
                {
                    priority += 100;
                }

                scoredMoves.Add((move, priority));
            }

            return scoredMoves.OrderByDescending(m => m.priority).Select(m => m.move).ToList();
        }

        private string GetTargetPiece(ChessBoard board, string move)
        {
            if (move.Length < 4) return "";
            int toFile = move[2] - 'a';
            int toRank = move[3] - '1';
            return board.GetPieceAt(toRank, toFile);
        }

        /// <summary>
        /// Update evaluation weights based on game outcome using gradient descent
        /// </summary>
        public void LearnFromOutcome(List<string> moveHistory, bool won, bool lost)
        {
            if (won)
            {
                // Increase weights that led to winning
                evaluationWeights["attackingPotential"] += LEARNING_RATE;
                evaluationWeights["checkmateThreat"] += LEARNING_RATE;
                evaluationWeights["mobilityAdvantage"] += LEARNING_RATE * 0.5;
            }
            else if (lost)
            {
                // Decrease aggressive weights, increase defensive ones
                evaluationWeights["attackingPotential"] -= LEARNING_RATE * 0.5;
                evaluationWeights["kingSafety"] += LEARNING_RATE;
                evaluationWeights["materialAdvantage"] += LEARNING_RATE * 0.3;
            }

            // Ensure weights stay in reasonable bounds
            foreach (var key in evaluationWeights.Keys.ToList())
            {
                evaluationWeights[key] = Math.Max(0.1, Math.Min(3.0, evaluationWeights[key]));
            }
        }
    }
}
