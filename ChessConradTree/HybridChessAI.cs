
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ChessConradTree;
using TensorSequenceTree = ConradTree.TensorSequenceTree;

namespace ChessConradTreeGUI
{
    // Enhanced AI that combines minimax with tensor predictions
    public class HybridChessAI
    {
        private TensorSequenceTree brain;
        private Random random;
        private const int BEAM_WIDTH = 5;

        private StockfishEngine stockfishEngine;

        public HybridChessAI(int contextWindow = 6)
        {
            brain = new TensorSequenceTree(contextWindow, 0.85f);
            random = new Random();
        }

        /// <summary>
        /// Set the Stockfish engine for legal move generation
        /// </summary>
        public void SetStockfishEngine(StockfishEngine engine)
        {
            this.stockfishEngine = engine;
        }

        /// <summary>
        /// Get legal moves using Stockfish engine
        /// </summary>
        private List<string> GetLegalMovesFromBoard(ChessBoard board)
        {
            if (stockfishEngine == null)
                return new List<string>();

            return stockfishEngine.GetLegalMoves(board);
        }

        public void LearnFromGame(List<string> moves)
        {
            Console.WriteLine($"Learning from game with {moves.Count} moves...");

            List<Tensor> tensors = new List<Tensor>();
            foreach (string move in moves)
            {
                tensors.Add(ChessMoveEncoder.EncodeMove(move));
            }

            if (tensors.Count > 0)
            {
                brain.Learn(tensors.ToArray());
            }
        }

        // Main move selection with hybrid approach - HEAVILY uses tensor predictions
        public string SelectMove(ChessBoard board, List<string> legalMoves, int depth = 5)
        {
            if (legalMoves.Count == 0)
                return null;

            if (legalMoves.Count == 1)
                return legalMoves[0];

            Console.WriteLine($"\n=== TENSOR-GUIDED MOVE SELECTION (Depth: {depth}) ===");

            // Use tensor predictions to guide beam search
            var beamMoves = GetBeamSearchCandidates(board, legalMoves);

            // Evaluate each candidate with minimax + tensor opponent prediction
            float bestScore = float.MinValue;
            string bestMove = beamMoves[0];

            var moveAnalysis = new List<(string move, float score, float tensorBonus, float opponentThreat)>();

            foreach (string move in beamMoves)
            {
                ChessBoard testBoard = board.Clone();
                testBoard.MakeMove(move);

                // Core minimax evaluation (now uses tensor predictions internally)
                float score = Minimax(testBoard, depth - 1, float.MinValue, float.MaxValue, false);

                // Add tensor guidance bonus for our move selection
                float tensorBonus = GetTensorBonus(board, move);

                // CRITICAL: Evaluate opponent's predicted counter-moves
                float opponentThreat = EvaluateOpponentCounterStrategy(testBoard);

                // Combined score with heavy tensor weighting
                float finalScore = score + (tensorBonus * 100.0f) - (opponentThreat * 80.0f);

                moveAnalysis.Add((move, finalScore, tensorBonus, opponentThreat));

                Console.WriteLine($"  {move}: Score={finalScore:F1} (Base={score:F1}, Tensor={tensorBonus:F2}, OpThreat={opponentThreat:F2})");

                if (finalScore > bestScore)
                {
                    bestScore = finalScore;
                    bestMove = move;
                }
            }

            // Show final decision
            Console.WriteLine($">>> SELECTED: {bestMove} with final score {bestScore:F1}");
            Console.WriteLine($">>> Predicted opponent response: {GetTopOpponentResponse(board, bestMove)}");

            return bestMove;
        }

        /// <summary>
        /// Evaluate opponent's counter-strategy using tensor predictions
        /// Returns threat level of opponent's best predicted responses
        /// </summary>
        private float EvaluateOpponentCounterStrategy(ChessBoard board)
        {
            List<string> opponentMoves = GetLegalMovesFromBoard(board);
            if (opponentMoves.Count == 0)
                return 0;

            // Use tensor to predict opponent's top 3 likely responses
            var predictedResponses = PredictOpponentMoves(board, opponentMoves, topK: 3);

            float maxThreat = 0;
            foreach (string response in predictedResponses)
            {
                ChessBoard testBoard = board.Clone();
                testBoard.MakeMove(response);

                float positionValue = EvaluatePosition(testBoard);
                float confidence = GetOpponentMoveConfidence(board, response);

                // Higher confidence = more concerning threat
                float threat = -positionValue * confidence;
                maxThreat = Math.Max(maxThreat, threat);
            }

            return maxThreat / 100.0f; // Normalize
        }

        /// <summary>
        /// Get the most likely opponent response for logging/analysis
        /// </summary>
        private string GetTopOpponentResponse(ChessBoard board, string ourMove)
        {
            ChessBoard testBoard = board.Clone();
            testBoard.MakeMove(ourMove);

            List<string> opponentMoves = GetLegalMovesFromBoard(testBoard);
            if (opponentMoves.Count == 0)
                return "none (checkmate/stalemate)";

            var predicted = PredictOpponentMoves(testBoard, opponentMoves, topK: 1);
            return predicted.Count > 0 ? predicted[0] : opponentMoves[0];
        }

        // Beam search guided by tensor predictions
        private List<string> GetBeamSearchCandidates(ChessBoard board, List<string> legalMoves)
        {
            if (legalMoves.Count <= BEAM_WIDTH)
                return new List<string>(legalMoves);

            // If we have learned patterns, use them
            if (brain.GetTensorSize() > 0 && board.moveHistory.Count > 0)
            {
                Tensor[] context = board.moveHistory
                    .TakeLast(brain.GetMaxContextWindow() - 1)
                    .Select(m => ChessMoveEncoder.EncodeMove(m))
                    .ToArray();

                if (context.Length > 0)
                {
                    var predictions = brain.GetTopPredictions(context, BEAM_WIDTH);

                    if (predictions.Count > 0)
                    {
                        var scoredMoves = new List<(string move, float score)>();

                        foreach (string move in legalMoves)
                        {
                            Tensor moveTensor = ChessMoveEncoder.EncodeMove(move);
                            float maxSimilarity = 0;

                            foreach (var (predTensor, confidence) in predictions)
                            {
                                float similarity = CosineSimilarity(moveTensor, predTensor) * confidence;
                                maxSimilarity = Math.Max(maxSimilarity, similarity);
                            }

                            scoredMoves.Add((move, maxSimilarity));
                        }

                        return scoredMoves
                            .OrderByDescending(m => m.score)
                            .Take(BEAM_WIDTH)
                            .Select(m => m.move)
                            .ToList();
                    }
                }
            }

            // Fallback: select random beam
            return legalMoves.OrderBy(x => random.Next()).Take(BEAM_WIDTH).ToList();
        }

        // Minimax with alpha-beta pruning - heavily uses tensor predictions for opponent moves
        private float Minimax(ChessBoard board, int depth, float alpha, float beta, bool isMaximizing)
        {
            if (depth == 0)
            {
                return EvaluatePositionWithOpponentPrediction(board);
            }

            // Get legal moves for current position
            List<string> legalMoves = GetLegalMovesFromBoard(board);

            if (legalMoves.Count == 0)
            {
                // Game over - checkmate or stalemate
                return isMaximizing ? -100000 : 100000;
            }

            if (isMaximizing)
            {
                float maxEval = float.MinValue;

                // For our moves, use standard alpha-beta
                foreach (string move in legalMoves.Take(8)) // Limit for performance
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    float eval = Minimax(testBoard, depth - 1, alpha, beta, false);
                    maxEval = Math.Max(maxEval, eval);
                    alpha = Math.Max(alpha, eval);

                    if (beta <= alpha)
                        break;
                }

                return maxEval;
            }
            else
            {
                // Opponent's turn - use TENSOR PREDICTIONS to anticipate their moves
                float minEval = float.PositiveInfinity;

                // Get tensor-predicted opponent moves with high precision
                var predictedOpponentMoves = PredictOpponentMoves(board, legalMoves, topK: 5);

                if (predictedOpponentMoves.Count == 0)
                    predictedOpponentMoves = legalMoves.Take(5).ToList();

                // Evaluate only the moves we predict opponent will make
                foreach (string move in predictedOpponentMoves)
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    float eval = Minimax(testBoard, depth - 1, alpha, beta, true);

                    // Weight by prediction confidence
                    float confidence = GetOpponentMoveConfidence(board, move);
                    eval = eval * confidence + eval * (1 - confidence) * 0.5f;

                    minEval = Math.Min(minEval, eval);
                    beta = Math.Min(beta, eval);

                    if (beta <= alpha)
                        break;
                }

                return minEval;
            }
        }

        // Position evaluation function
        private float EvaluatePosition(ChessBoard board)
        {
            float score = 0;

            // Material count
            score += CountMaterial(board);

            // Add small random factor for variety
            score += (float)(random.NextDouble() * 20 - 10);

            return score;
        }

        private float CountMaterial(ChessBoard board)
        {
            float score = 0;
            string fen = board.GetFEN().Split(' ')[0];

            foreach (char c in fen)
            {
                score += c switch
                {
                    'P' => 100,
                    'N' => 320,
                    'B' => 330,
                    'R' => 500,
                    'Q' => 900,
                    'K' => 20000,
                    'p' => -100,
                    'n' => -320,
                    'b' => -330,
                    'r' => -500,
                    'q' => -900,
                    'k' => -20000,
                    _ => 0
                };
            }

            return score;
        }

        private float GetTensorBonus(ChessBoard board, string move)
        {
            if (brain.GetTensorSize() == 0 || board.moveHistory.Count == 0)
                return 0;

            Tensor[] context = board.moveHistory
                .TakeLast(brain.GetMaxContextWindow() - 1)
                .Select(m => ChessMoveEncoder.EncodeMove(m))
                .ToArray();

            if (context.Length == 0)
                return 0;

            var predictions = brain.GetTopPredictions(context, 3);
            if (predictions.Count == 0)
                return 0;

            Tensor moveTensor = ChessMoveEncoder.EncodeMove(move);
            float maxConfidence = 0;

            foreach (var (predTensor, confidence) in predictions)
            {
                float similarity = CosineSimilarity(moveTensor, predTensor);
                maxConfidence = Math.Max(maxConfidence, similarity * confidence);
            }

            return maxConfidence * 50; // Scale bonus appropriately
        }

        private float CosineSimilarity(Tensor a, Tensor b)
        {
            if (a.Size != b.Size) return 0;

            float dot = 0, magA = 0, magB = 0;
            for (int i = 0; i < a.Size; i++)
            {
                dot += a.Data[i] * b.Data[i];
                magA += a.Data[i] * a.Data[i];
                magB += b.Data[i] * b.Data[i];
            }

            magA = (float)Math.Sqrt(magA);
            magB = (float)Math.Sqrt(magB);

            if (magA < 1e-8f || magB < 1e-8f) return 0;
            return dot / (magA * magB);
        }

        /// <summary>
        /// CRITICAL: Predict opponent's most likely moves using tensor network
        /// This is where we leverage our learned patterns to anticipate enemy AI behavior
        /// </summary>
        private List<string> PredictOpponentMoves(ChessBoard board, List<string> legalMoves, int topK = 5)
        {
            if (brain.GetTensorSize() == 0 || board.moveHistory.Count == 0)
            {
                // No training data - return best heuristic moves
                return legalMoves.Take(topK).ToList();
            }

            // Build context from recent moves
            Tensor[] context = board.moveHistory
                .TakeLast(brain.GetMaxContextWindow())
                .Select(m => ChessMoveEncoder.EncodeMove(m))
                .ToArray();

            if (context.Length == 0)
                return legalMoves.Take(topK).ToList();

            // Get tensor predictions for next move
            var predictions = brain.GetTopPredictions(context, topK * 2);

            if (predictions.Count == 0)
                return legalMoves.Take(topK).ToList();

            // Score each legal move by how well it matches our predictions
            var scoredMoves = new List<(string move, float confidence)>();

            foreach (string move in legalMoves)
            {
                Tensor moveTensor = ChessMoveEncoder.EncodeMove(move);
                float maxConfidence = 0;

                // Compare against all predictions
                foreach (var (predTensor, predConfidence) in predictions)
                {
                    float similarity = CosineSimilarity(moveTensor, predTensor);
                    float weightedScore = similarity * predConfidence;
                    maxConfidence = Math.Max(maxConfidence, weightedScore);
                }

                scoredMoves.Add((move, maxConfidence));
            }

            // Return top K moves by prediction confidence
            var topMoves = scoredMoves
                .OrderByDescending(m => m.confidence)
                .Take(topK)
                .Select(m => m.move)
                .ToList();

            Console.WriteLine($"[TENSOR PREDICTION] Opponent likely moves: {string.Join(", ", topMoves.Take(3))}");

            return topMoves;
        }

        /// <summary>
        /// Get confidence score for how likely opponent will make this move
        /// </summary>
        private float GetOpponentMoveConfidence(ChessBoard board, string move)
        {
            if (brain.GetTensorSize() == 0 || board.moveHistory.Count == 0)
                return 0.5f; // Default neutral confidence

            Tensor[] context = board.moveHistory
                .TakeLast(brain.GetMaxContextWindow())
                .Select(m => ChessMoveEncoder.EncodeMove(m))
                .ToArray();

            if (context.Length == 0)
                return 0.5f;

            var predictions = brain.GetTopPredictions(context, 10);
            if (predictions.Count == 0)
                return 0.5f;

            Tensor moveTensor = ChessMoveEncoder.EncodeMove(move);
            float maxConfidence = 0;

            foreach (var (predTensor, confidence) in predictions)
            {
                float similarity = CosineSimilarity(moveTensor, predTensor);
                maxConfidence = Math.Max(maxConfidence, similarity * confidence);
            }

            return Math.Min(1.0f, maxConfidence);
        }

        /// <summary>
        /// Enhanced position evaluation using tensor predictions of opponent strategy
        /// </summary>
        private float EvaluatePositionWithOpponentPrediction(ChessBoard board)
        {
            float baseScore = EvaluatePosition(board);

            // Add bonus/penalty based on predicted opponent responses
            if (brain.GetTensorSize() > 0 && board.moveHistory.Count > 0)
            {
                // Simulate one opponent move ahead using tensor prediction
                List<string> opponentMoves = GetLegalMovesFromBoard(board);
                if (opponentMoves.Count > 0)
                {
                    var predictedMoves = PredictOpponentMoves(board, opponentMoves, topK: 3);

                    float opponentThreatScore = 0;
                    foreach (string opponentMove in predictedMoves)
                    {
                        ChessBoard testBoard = board.Clone();
                        testBoard.MakeMove(opponentMove);

                        float threatLevel = EvaluatePosition(testBoard);
                        float confidence = GetOpponentMoveConfidence(board, opponentMove);

                        // Weight by prediction confidence
                        opponentThreatScore += threatLevel * confidence;
                    }

                    // Penalize positions where opponent has strong predicted responses
                    baseScore -= opponentThreatScore * 0.3f;
                }
            }

            return baseScore;
        }

        /// <summary>
        /// Helper to get legal moves (placeholder - implement based on your engine)
        /// </summary>
        private List<string> GetLegalMovesFromBoard(ChessBoard board)
        {
            // This needs to be implemented to get legal moves
            // For now, return empty list as placeholder
            return new List<string>();
        }

        public string GetStatistics()
        {
            return brain.GetStatistics();
        }

        public void SaveModel(string filePath)
        {
            try
            {
                if (brain != null)
                {
                    brain.SaveToFile(filePath);
                    Console.WriteLine($"AI model saved to {filePath}");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error saving AI model: {ex.Message}");
                throw;
            }
        }

        public void LoadModel(string filePath)
        {
            try
            {
                if (File.Exists(filePath))
                {
                    brain = TensorSequenceTree.LoadFromFile(filePath);
                    Console.WriteLine($"AI model loaded from {filePath}");
                }
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Error loading AI model: {ex.Message}");
                throw;
            }
        }

        public bool ModelExists(string filePath)
        {
            return File.Exists(filePath);
        }
    }
}
