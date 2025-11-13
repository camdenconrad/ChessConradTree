
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using ChessConradTree;
using TensorSequenceTree = RepliKate.TensorSequenceTree;

namespace ChessConradTreeGUI
{
    // RepliKate: Tensor-based chess AI that learns from gameplay
    public class HybridChessAI
    {
        private TensorSequenceTree brain;
        private Random random;
        private const int BEAM_WIDTH = 5;

        private StockfishEngine stockfishEngine;

        // META-EXPLOITATION: Track opponent mistake patterns
        private Dictionary<string, OpponentExploitationPattern> exploitationPatterns;
        private List<GameExploitationData> exploitationMemory;
        private const int MAX_EXPLOITATION_MEMORY = 1000;

        /// <summary>
        /// Tracks how opponent tends to lose - setup states that lead to opponent evaluation reversals
        /// </summary>
        private class OpponentExploitationPattern
        {
            public string PatternSignature;
            public float OpponentErrorFrequency;
            public float AverageEvaluationReversal;
            public int Occurrences;
            public List<string> SetupMoves;
        }

        /// <summary>
        /// Records exploitation opportunities from actual games
        /// </summary>
        private class GameExploitationData
        {
            public string BoardStateSignature;
            public float OpponentEvaluationBefore;
            public float OpponentEvaluationAfter;
            public float EvaluationReversal;
            public List<string> LeadupMoves;
        }

        public HybridChessAI(int contextWindow = 120)
        {
            brain = new TensorSequenceTree(contextWindow, 0.85f);
            random = new Random();
            exploitationPatterns = new Dictionary<string, OpponentExploitationPattern>();
            exploitationMemory = new List<GameExploitationData>();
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

        private readonly object learningLock = new object();

        public enum GameOutcome { WhiteWin, BlackWin, Draw, Unknown }

        /// <summary>
        /// Learn from game with outcome awareness - prioritizes winning moves
        /// </summary>
        public void LearnFromGame(List<string> moves, GameOutcome outcome = GameOutcome.Unknown, bool weAreWhite = true)
        {
            Console.WriteLine(outcome+ "/n");
            if (moves.Count == 0) return;

            Console.WriteLine($"Learning from game with {moves.Count} moves (Outcome: {outcome})...");

            // Determine if we should learn from this game strongly
            bool weWon = (weAreWhite && outcome == GameOutcome.WhiteWin) || 
                        (!weAreWhite && outcome == GameOutcome.BlackWin);
            bool weLost = (weAreWhite && outcome == GameOutcome.BlackWin) || 
                         (!weAreWhite && outcome == GameOutcome.WhiteWin);

            List<Tensor> tensors = new List<Tensor>();

            if (weWon)
            {
                // LEARN FROM ALL MOVES if we won (these are winning patterns!)
                foreach (string move in moves)
                {
                    tensors.Add(ChessMoveEncoder.EncodeMove(move));
                }

                Console.WriteLine($"  ✅ REINFORCING WINNING PATTERNS ({moves.Count} moves)");
                lock (learningLock)
                {
                    // Learn 3x for winning games
                    for (int i = 0; i < 3; i++)
                    {
                        brain.Learn(tensors.ToArray());
                    }
                }
            }
            else if (outcome == GameOutcome.Unknown)
            {
                // Unknown outcome - just learn normally once
                foreach (string move in moves)
                {
                    tensors.Add(ChessMoveEncoder.EncodeMove(move));
                }

                Console.WriteLine($"  📚 Learning from game with unknown outcome ({moves.Count} moves)");
                lock (learningLock)
                {
                    brain.Learn(tensors.ToArray());
                }
            }
            else if (weLost)
            {
                // When we LOST, learn OPPONENT's moves (what beat us)
                // This helps us predict and counter opponent strategies
                Console.WriteLine($"  🎯 LEARNING OPPONENT WINNING PATTERNS (to exploit later)");

                List<Tensor> opponentMoves = new List<Tensor>();
                for (int i = 0; i < moves.Count; i++)
                {
                    // Extract opponent's moves (alternating turns)
                    bool isOpponentMove = weAreWhite ? (i % 2 == 1) : (i % 2 == 0);
                    if (isOpponentMove)
                    {
                        opponentMoves.Add(ChessMoveEncoder.EncodeMove(moves[i]));
                    }
                }

                if (opponentMoves.Count > 0)
                {
                    lock (learningLock)
                    {
                        // Learn opponent patterns 2x (helps prediction accuracy)
                        for (int i = 0; i < 2; i++)
                        {
                            brain.Learn(opponentMoves.ToArray());
                        }
                    }
                }
            }
            else if (outcome == GameOutcome.Draw)
            {
                // For draws, learn lightly (not as valuable as wins)
                Console.WriteLine($"  ⚖️ Learning from draw (light weighting)");
                foreach (string move in moves)
                {
                    tensors.Add(ChessMoveEncoder.EncodeMove(move));
                }

                lock (learningLock)
                {
                    brain.Learn(tensors.ToArray());
                }
            }
        }

        /// <summary>
        /// Game data structure for batch learning with outcomes
        /// </summary>
        public class GameData
        {
            public List<string> Moves { get; set; }
            public GameOutcome Outcome { get; set; }
            public bool WeAreWhite { get; set; }
        }

        /// <summary>
        /// OPTIMIZED: Batch learn from multiple games at once - MUCH faster for parallel training
        /// Thread-safe batch processing + META-EXPLOITATION learning + OUTCOME-BASED WEIGHTING
        /// </summary>
        public void BatchLearnFromGames(List<GameData> games)
        {
            if (games.Count == 0) return;

            Console.WriteLine($"🚀 BATCH LEARNING from {games.Count} games in parallel...");
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();

            // Categorize games by outcome for weighted learning
            var winningGames = games.Where(g => 
                (g.WeAreWhite && g.Outcome == GameOutcome.WhiteWin) || 
                (!g.WeAreWhite && g.Outcome == GameOutcome.BlackWin)).ToList();
            var losingGames = games.Where(g => 
                (g.WeAreWhite && g.Outcome == GameOutcome.BlackWin) || 
                (!g.WeAreWhite && g.Outcome == GameOutcome.WhiteWin)).ToList();
            var drawGames = games.Where(g => g.Outcome == GameOutcome.Draw).ToList();

            Console.WriteLine($"  Wins: {winningGames.Count}, Losses: {losingGames.Count}, Draws: {drawGames.Count}");

            // Convert games to tensors in parallel with outcome weighting
            var allTensorSequences = new System.Collections.Concurrent.ConcurrentBag<(Tensor[] tensors, int weight)>();
            var exploitationData = new System.Collections.Concurrent.ConcurrentBag<GameExploitationData>();

            // Process winning games (highest priority - learn 3x)
            Parallel.ForEach(winningGames, game =>
            {
                List<Tensor> tensors = new List<Tensor>();
                foreach (string move in game.Moves)
                {
                    tensors.Add(ChessMoveEncoder.EncodeMove(move));
                }
                if (tensors.Count > 0)
                {
                    allTensorSequences.Add((tensors.ToArray(), 3)); // Weight: 3x
                }

                var exploitData = ExtractExploitationPatternsFromGame(game.Moves);
                foreach (var pattern in exploitData)
                {
                    exploitationData.Add(pattern);
                }
            });

            // Process losing games - extract OPPONENT patterns (learn 2x)
            Parallel.ForEach(losingGames, game =>
            {
                List<Tensor> opponentMoves = new List<Tensor>();
                for (int i = 0; i < game.Moves.Count; i++)
                {
                    bool isOpponentMove = game.WeAreWhite ? (i % 2 == 1) : (i % 2 == 0);
                    if (isOpponentMove)
                    {
                        opponentMoves.Add(ChessMoveEncoder.EncodeMove(game.Moves[i]));
                    }
                }
                if (opponentMoves.Count > 0)
                {
                    allTensorSequences.Add((opponentMoves.ToArray(), 2)); // Weight: 2x
                }

                var exploitData = ExtractExploitationPatternsFromGame(game.Moves);
                foreach (var pattern in exploitData)
                {
                    exploitationData.Add(pattern);
                }
            });

            // Process draws (lowest priority - learn 1x)
            Parallel.ForEach(drawGames, game =>
            {
                List<Tensor> tensors = new List<Tensor>();
                foreach (string move in game.Moves)
                {
                    tensors.Add(ChessMoveEncoder.EncodeMove(move));
                }
                if (tensors.Count > 0)
                {
                    allTensorSequences.Add((tensors.ToArray(), 1)); // Weight: 1x
                }
            });

            // Batch learn all sequences with weighting (single lock for efficiency)
            lock (learningLock)
            {
                foreach (var (tensorSequence, weight) in allTensorSequences)
                {
                    for (int i = 0; i < weight; i++)
                    {
                        brain.Learn(tensorSequence);
                    }
                }

                // Learn exploitation patterns
                foreach (var exploitData in exploitationData)
                {
                    LearnExploitationPattern(exploitData);
                }
            }

            stopwatch.Stop();
            Console.WriteLine($"✅ Batch learning complete in {stopwatch.ElapsedMilliseconds}ms ({games.Count} games)");
            Console.WriteLine($"🎯 Learned {exploitationPatterns.Count} opponent exploitation patterns");
        }

        /// <summary>
        /// Backward compatibility - converts simple list to GameData format
        /// </summary>
        public void BatchLearnFromGames(List<List<string>> gameHistories)
        {
            var games = gameHistories.Select(moves => new GameData
            {
                Moves = moves,
                Outcome = GameOutcome.Unknown,
                WeAreWhite = true
            }).ToList();

            BatchLearnFromGames(games);
        }

        /// <summary>
        /// Fast move selection for training - reduced depth, no logging
        /// </summary>
        public string SelectMoveForTraining(ChessBoard board, List<string> legalMoves, int depth = 2)
        {
            if (legalMoves.Count == 0)
                return null;

            if (legalMoves.Count == 1)
                return legalMoves[0];

            // Simplified beam search without logging
            var beamMoves = GetBeamSearchCandidates(board, legalMoves);

            float bestScore = float.MinValue;
            string bestMove = beamMoves[0];

            foreach (string move in beamMoves)
            {
                ChessBoard testBoard = board.Clone();
                testBoard.MakeMove(move);

                // Fast shallow minimax
                float score = Minimax(testBoard, depth - 1, float.MinValue, float.MaxValue, false);
                float tensorBonus = GetTensorBonus(board, move);
                float finalScore = score + (tensorBonus * 50.0f);

                if (finalScore > bestScore)
                {
                    bestScore = finalScore;
                    bestMove = move;
                }
            }

            return bestMove;
        }

        // TENSOR-FIRST STRATEGIC PLANNING: Tensor primary, Minimax fallback only
        // Tensor makes all decisions when data is available
        // Minimax only used when NO tensor data exists
        public string SelectMove(ChessBoard board, List<string> legalMoves, int depth = 5)
        {
            if (legalMoves.Count == 0)
                return null;

            if (legalMoves.Count == 1)
                return legalMoves[0];

            // Check if we have tensor data available
            bool hasTensorData = brain.GetTensorSize() > 0 && board.moveHistory.Count > 0;

            if (hasTensorData)
            {
                Console.WriteLine($"\n=== TENSOR-BASED MOVE SELECTION ===");

                // TENSOR PRIMARY: Use learned patterns to select moves
                var beamMoves = GetBeamSearchCandidates(board, legalMoves);

                float bestScore = float.MinValue;
                string bestMove = beamMoves[0];

                foreach (string move in beamMoves)
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    // TENSOR: Move pattern analysis and prediction
                    float tensorBonus = GetTensorBonus(board, move);

                    // TENSOR: Multi-move opponent prediction and threat analysis
                    float opponentThreat = EvaluateOpponentCounterStrategy(testBoard);

                    // META-EXPLOITATION: Learned opponent weakness patterns
                    float exploitationBias = GetExploitationBias(board, move);

                    // TENSOR-ONLY SCORING:
                    // - Tensor patterns: 1000.0x weight (PRIMARY INTELLIGENCE - learned sequences, 0-1 range)
                    // - Opponent threat prediction: -150.0x weight (tensor-predicted counter-play, 0-100 range)
                    // - Exploitation patterns: 200.0x weight (meta-game weaknesses, 0-100 range)
                    float tensorComponent = tensorBonus * 1000.0f;
                    float threatComponent = opponentThreat * 150.0f;
                    float exploitComponent = exploitationBias * 200.0f;

                    float finalScore = tensorComponent - threatComponent + exploitComponent;

                    // Debug output
                    Console.WriteLine($"  {move}:");
                    Console.WriteLine($"    Final={finalScore:F1} | Tensor={tensorComponent:F1} | Threat={threatComponent:F1} | Exploit={exploitComponent:F1}");
                    Console.WriteLine($"    Raw: tensor={tensorBonus:F3}, threat={opponentThreat:F2}, exploit={exploitationBias:F2}");

                    if (finalScore > bestScore)
                    {
                        bestScore = finalScore;
                        bestMove = move;
                    }
                }

                // Show final decision with tensor analysis
                Console.WriteLine($">>> SELECTED: {bestMove} with tensor score {bestScore:F1}");
                Console.WriteLine($">>> Predicted opponent response: {GetTopOpponentResponse(board, bestMove)}");
                Console.WriteLine($">>> Decision made using TENSOR INTELLIGENCE");

                return bestMove;
            }
            else
            {
                // FALLBACK: No tensor data available, use minimax
                Console.WriteLine($"\n=== MINIMAX FALLBACK (No Tensor Data - Depth: {depth}) ===");

                var beamMoves = legalMoves.Take(BEAM_WIDTH * 2).ToList();

                float bestScore = float.MinValue;
                string bestMove = beamMoves[0];

                foreach (string move in beamMoves)
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    // MINIMAX: Deep strategic evaluation (only when no tensor data)
                    float strategicScore = Minimax(testBoard, depth - 1, float.MinValue, float.MaxValue, false);

                    Console.WriteLine($"  {move}:");
                    Console.WriteLine($"    Minimax Score={strategicScore:F2}");

                    if (strategicScore > bestScore)
                    {
                        bestScore = strategicScore;
                        bestMove = move;
                    }
                }

                Console.WriteLine($">>> SELECTED: {bestMove} with minimax score {bestScore:F1}");
                Console.WriteLine($">>> Decision made using MINIMAX FALLBACK (no tensor data)");

                return bestMove;
            }
        }

        /// <summary>
        /// Evaluate opponent's counter-strategy using tensor predictions
        /// Returns threat level of opponent's best predicted responses (0-100 range)
        /// </summary>
        private float EvaluateOpponentCounterStrategy(ChessBoard board)
        {
            List<string> opponentMoves = GetLegalMovesFromBoard(board);
            if (opponentMoves.Count == 0)
                return 0;

            // Use tensor to predict opponent's top 3 likely responses
            var predictedResponses = PredictOpponentMoves(board, opponentMoves, topK: 3);

            if (predictedResponses.Count == 0)
                return 0;

            float maxThreat = 0;
            foreach (string response in predictedResponses)
            {
                ChessBoard testBoard = board.Clone();
                testBoard.MakeMove(response);

                float positionValue = EvaluatePosition(testBoard);
                float confidence = GetOpponentMoveConfidence(board, response);

                // Higher confidence = more concerning threat
                // positionValue is already normalized (±500 range)
                float threat = -positionValue * confidence;
                maxThreat = Math.Max(maxThreat, threat);
            }

            // Clamp to reasonable range (0-100)
            return Math.Max(0, Math.Min(100, maxThreat));
        }

        /// <summary>
        /// Get the most likely opponent response for logging/analysis
        /// Returns a descriptive string like: "Black Knight g8→f6" or "Black Pawn e4x f5"
        /// </summary>
        private string GetTopOpponentResponse(ChessBoard board, string ourMove)
        {
            ChessBoard positionAfterOurMove = board.Clone();
            positionAfterOurMove.MakeMove(ourMove);

            List<string> opponentMoves = GetLegalMovesFromBoard(positionAfterOurMove);
            if (opponentMoves.Count == 0)
                return "Game over: no legal moves (checkmate or stalemate)";

            var predicted = PredictOpponentMoves(positionAfterOurMove, opponentMoves, topK: 1);
            string opponentUci = predicted.Count > 0 ? predicted[0] : opponentMoves[0];

            return DescribeMove(positionAfterOurMove, opponentUci, sideToMoveIsWhite: positionAfterOurMove.WhiteToMove);
        }

        // Convert a UCI move to a short human-readable description using the board BEFORE the move is made
        private string DescribeMove(ChessBoard boardBeforeMove, string uciMove, bool sideToMoveIsWhite)
        {
            // Basic UCI: e2e4, with optional promotion like e7e8q
            if (string.IsNullOrEmpty(uciMove) || uciMove.Length < 4)
                return uciMove ?? string.Empty;

            int fromFile = uciMove[0] - 'a';
            int fromRank = uciMove[1] - '1';
            int toFile = uciMove[2] - 'a';
            int toRank = uciMove[3] - '1';

            string fromPiece = boardBeforeMove.GetPieceAt(fromRank, fromFile);
            string toPiece = boardBeforeMove.GetPieceAt(toRank, toFile);

            string color = sideToMoveIsWhite ? "White" : "Black";
            string pieceName = GetPieceName(fromPiece);

            string fromSq = Algebraic(fromFile, fromRank);
            string toSq = Algebraic(toFile, toRank);

            bool isCapture = !string.IsNullOrEmpty(toPiece);

            // Castling detection (king moves two files)
            if (!string.IsNullOrEmpty(fromPiece) && char.ToUpperInvariant(fromPiece[0]) == 'K' && Math.Abs(toFile - fromFile) == 2)
            {
                bool kingSide = toFile > fromFile;
                return $"{color} castles {(kingSide ? "kingside" : "queenside")}";
            }

            // Promotion annotation
            string promoText = string.Empty;
            if (uciMove.Length >= 5)
            {
                char promo = uciMove[4];
                promoText = $"= {GetPieceName(promo, isUpper: sideToMoveIsWhite)}";
            }

            if (isCapture)
            {
                return $"{color} {pieceName} {fromSq}x{toSq}{(string.IsNullOrEmpty(promoText) ? "" : " " + promoText)}";
            }
            else
            {
                return $"{color} {pieceName} {fromSq}→{toSq}{(string.IsNullOrEmpty(promoText) ? "" : " " + promoText)}";
            }
        }

        private static string Algebraic(int file, int rank)
        {
            return $"{(char)('a' + file)}{(char)('1' + rank)}";
        }

        private static string GetPieceName(string pieceSymbol)
        {
            if (string.IsNullOrEmpty(pieceSymbol)) return "Piece";
            char p = pieceSymbol[0];
            bool isWhite = char.IsUpper(p);
            return GetPieceName(char.ToLowerInvariant(p), isUpper: isWhite);
        }

        private static string GetPieceName(char piece, bool isUpper)
        {
            switch (char.ToLowerInvariant(piece))
            {
                case 'k': return "King";
                case 'q': return "Queen";
                case 'r': return "Rook";
                case 'b': return "Bishop";
                case 'n': return "Knight";
                case 'p': return "Pawn";
                default: return "Piece";
            }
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

        // HYBRID MINIMAX: Deep strategic planning with tensor-guided pruning
        // Tensor predicts opponent moves to focus search on likely lines
        // This allows us to search deeply (5-6 ply) by intelligently pruning the tree
        private float Minimax(ChessBoard board, int depth, float alpha, float beta, bool isMaximizing)
        {
            // Get legal moves for current position
            List<string> legalMoves = GetLegalMovesFromBoard(board);

            if (legalMoves.Count == 0)
            {
                // Game over - checkmate or stalemate
                // Use reasonable penalty that doesn't overwhelm tensor/exploitation (±1000)
                return isMaximizing ? -1000 : 1000;
            }

            if (depth == 0)
            {
                // Leaf node - evaluate with tensor-enhanced position evaluation
                return EvaluatePositionWithOpponentPrediction(board);
            }

            if (isMaximizing)
            {
                // OUR MOVES: Evaluate top candidates (pruned for performance)
                float maxEval = float.MinValue;

                // Order moves by quick heuristic + tensor guidance for better alpha-beta
                var orderedMoves = OrderMovesByHeuristic(board, legalMoves).Take(10);

                foreach (string move in orderedMoves)
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    float eval = Minimax(testBoard, depth - 1, alpha, beta, false);
                    maxEval = Math.Max(maxEval, eval);
                    alpha = Math.Max(alpha, eval);

                    if (beta <= alpha)
                        break; // Alpha-beta cutoff
                }

                return maxEval;
            }
            else
            {
                // OPPONENT MOVES: Use TENSOR to predict their most likely responses
                // This is the key collaboration - we don't search all moves, just likely ones!
                float minEval = float.PositiveInfinity;

                // TENSOR INTELLIGENCE: Predict top 6 opponent moves with confidence scores
                var predictedMoves = PredictOpponentMoves(board, legalMoves, topK: 6);

                if (predictedMoves.Count == 0)
                {
                    // Fallback if no predictions available
                    predictedMoves = OrderMovesByHeuristic(board, legalMoves).Take(6).ToList();
                }

                // Search only the predicted opponent moves (tensor-guided pruning!)
                foreach (string move in predictedMoves)
                {
                    ChessBoard testBoard = board.Clone();
                    testBoard.MakeMove(move);

                    float eval = Minimax(testBoard, depth - 1, alpha, beta, true);

                    // Weight evaluation by tensor's confidence in this move
                    float confidence = GetOpponentMoveConfidence(board, move);

                    // High confidence predictions are more heavily weighted
                    if (confidence > 0.7f)
                        eval *= 1.1f; // Emphasize likely opponent moves

                    minEval = Math.Min(minEval, eval);
                    beta = Math.Min(beta, eval);

                    if (beta <= alpha)
                        break; // Alpha-beta cutoff
                }

                return minEval;
            }
        }

        /// <summary>
        /// Order moves by quick heuristic + tensor guidance for better alpha-beta pruning
        /// </summary>
        private List<string> OrderMovesByHeuristic(ChessBoard board, List<string> moves)
        {
            var scored = new List<(string move, float score)>();

            foreach (var move in moves)
            {
                float score = 0;

                // Captures are high priority
                string targetPiece = GetTargetPiece(board, move);
                if (!string.IsNullOrEmpty(targetPiece))
                    score += 1000;

                // Tensor bonus for move ordering
                float tensorBonus = GetTensorBonus(board, move);
                score += tensorBonus * 500;

                // Center control
                int toFile = move.Length >= 3 ? move[2] - 'a' : 0;
                int toRank = move.Length >= 4 ? move[3] - '1' : 0;
                if (toFile >= 2 && toFile <= 5 && toRank >= 2 && toRank <= 5)
                    score += 50;

                scored.Add((move, score));
            }

            return scored.OrderByDescending(m => m.score).Select(m => m.move).ToList();
        }

        private string GetTargetPiece(ChessBoard board, string move)
        {
            if (move.Length < 4) return "";
            int toFile = move[2] - 'a';
            int toRank = move[3] - '1';
            try
            {
                return board.GetPieceAt(toRank, toFile);
            }
            catch
            {
                return "";
            }
        }

        // HYBRID: Classical chess evaluation + Tensor predictions + Meta-exploitation
        // Balanced system that combines all three approaches
        // Returns normalized score in reasonable range for combination with other systems
        private float EvaluatePosition(ChessBoard board)
        {
            // Classical evaluation components (all properly scaled)
            float materialScore = EvaluateMaterial(board);           // ±3000 range
            float positionalScore = EvaluatePositionalFactors(board); // ±200 range
            float tacticalScore = EvaluateTacticalPatterns(board);   // ±100 range
            float mobilityScore = EvaluateMobility(board);           // ±100 range
            float kingSafetyScore = EvaluateKingSafety(board);       // ±100 range
            float pawnStructureScore = EvaluatePawnStructure(board); // ±100 range

            // Determine game phase for dynamic weighting
            GamePhase phase = DetermineGamePhase(board);

            // Weight classical evaluation based on game phase
            float classicalScore = 0;
            switch (phase)
            {
                case GamePhase.Opening:
                    classicalScore = materialScore * 1.0f + positionalScore * 1.5f + 
                                   mobilityScore * 1.2f + kingSafetyScore * 0.8f + 
                                   pawnStructureScore * 0.6f + tacticalScore * 1.0f;
                    break;
                case GamePhase.Middlegame:
                    classicalScore = materialScore * 1.0f + positionalScore * 1.0f + 
                                   mobilityScore * 1.0f + kingSafetyScore * 1.3f + 
                                   pawnStructureScore * 0.8f + tacticalScore * 1.5f;
                    break;
                case GamePhase.Endgame:
                    classicalScore = materialScore * 1.2f + positionalScore * 0.7f + 
                                   mobilityScore * 0.8f + kingSafetyScore * 1.5f + 
                                   pawnStructureScore * 1.2f + tacticalScore * 0.6f;
                    break;
            }

            // NORMALIZE to reasonable range (typically ±500 for normal positions)
            // This makes it comparable to tensor and exploitation scores
            classicalScore = classicalScore / 10.0f;

            // Add small random factor for variety (prevents deterministic play)
            classicalScore += (float)(random.NextDouble() * 2 - 1);

            // DEBUG: Verify normalization is working
            if (Math.Abs(classicalScore) > 5000)
            {
                Console.WriteLine($"⚠️ WARNING: Classical score too high: {classicalScore}");
            }

            return classicalScore;
        }

        private enum GamePhase { Opening, Middlegame, Endgame }

        private GamePhase DetermineGamePhase(ChessBoard board)
        {
            int moveCount = board.moveHistory.Count;
            int pieceCount = CountTotalPieces(board);

            if (moveCount < 20 && pieceCount > 28)
                return GamePhase.Opening;
            else if (pieceCount <= 12 || moveCount > 60)
                return GamePhase.Endgame;
            else
                return GamePhase.Middlegame;
        }

        private int CountTotalPieces(ChessBoard board)
        {
            int count = 0;
            string fen = board.GetFEN().Split(' ')[0];
            foreach (char c in fen)
            {
                if (char.IsLetter(c))
                    count++;
            }
            return count;
        }

        // Classical material evaluation with proper piece values
        // King is NOT included (presence is binary, not a material advantage)
        private float EvaluateMaterial(ChessBoard board)
        {
            float score = 0;
            string fen = board.GetFEN().Split(' ')[0];

            foreach (char c in fen)
            {
                score += c switch
                {
                    'P' => 100,   // Pawn
                    'N' => 320,   // Knight
                    'B' => 330,   // Bishop (slightly better than knight)
                    'R' => 500,   // Rook
                    'Q' => 900,   // Queen
                    'K' => 0,     // King not counted in material
                    'p' => -100,
                    'n' => -320,
                    'b' => -330,
                    'r' => -500,
                    'q' => -900,
                    'k' => 0,     // King not counted in material
                    _ => 0
                };
            }

            return score;
        }

        // Positional evaluation using piece-square tables
        private float EvaluatePositionalFactors(ChessBoard board)
        {
            float score = 0;

            try
            {
                for (int rank = 0; rank < 8; rank++)
                {
                    for (int file = 0; file < 8; file++)
                    {
                        string piece = board.GetPieceAt(rank, file);
                        if (string.IsNullOrEmpty(piece)) continue;

                        bool isWhite = char.IsUpper(piece[0]);
                        char pieceType = char.ToLower(piece[0]);

                        float posValue = GetPieceSquareValue(pieceType, rank, file, isWhite);
                        score += isWhite ? posValue : -posValue;
                    }
                }
            }
            catch { }

            return score;
        }

        // Piece-square tables for positional evaluation
        private float GetPieceSquareValue(char pieceType, int rank, int file, bool isWhite)
        {
            // Adjust rank for black pieces (mirror the board)
            int r = isWhite ? rank : 7 - rank;

            return pieceType switch
            {
                'p' => GetPawnSquareValue(r, file),
                'n' => GetKnightSquareValue(r, file),
                'b' => GetBishopSquareValue(r, file),
                'r' => GetRookSquareValue(r, file),
                'q' => GetQueenSquareValue(r, file),
                'k' => GetKingSquareValue(r, file),
                _ => 0
            };
        }

        private float GetPawnSquareValue(int rank, int file)
        {
            // Pawns are more valuable as they advance
            float[] rankBonus = { 0, 5, 10, 20, 35, 50, 70, 90 };
            // Central pawns slightly more valuable
            float centerBonus = (file == 3 || file == 4) ? 5 : 0;
            return rankBonus[rank] + centerBonus;
        }

        private float GetKnightSquareValue(int rank, int file)
        {
            // Knights are best in center, weak on edges
            int distFromCenter = Math.Abs(rank - 3) + Math.Abs(file - 3);
            return 20 - (distFromCenter * 3);
        }

        private float GetBishopSquareValue(int rank, int file)
        {
            // Bishops prefer long diagonals and center
            bool onLongDiagonal = (rank == file) || (rank + file == 7);
            bool inCenter = (rank >= 2 && rank <= 5 && file >= 2 && file <= 5);
            return (onLongDiagonal ? 10 : 0) + (inCenter ? 8 : 0);
        }

        private float GetRookSquareValue(int rank, int file)
        {
            // Rooks prefer 7th rank and open files
            float seventhRankBonus = (rank == 6) ? 25 : 0;
            return seventhRankBonus;
        }

        private float GetQueenSquareValue(int rank, int file)
        {
            // Queen is flexible but should avoid early exposure
            bool tooEarlyCenter = (rank >= 3 && rank <= 4);
            return tooEarlyCenter ? -10 : 5;
        }

        private float GetKingSquareValue(int rank, int file)
        {
            // King should castle (stay on edges) in opening/middlegame
            // In endgame, king should be centralized
            bool onEdge = (file <= 1 || file >= 6);
            return onEdge ? 15 : -15; // Simplified - would need game phase
        }

        // Evaluate tactical patterns
        private float EvaluateTacticalPatterns(ChessBoard board)
        {
            float score = 0;

            try
            {
                // Check for pieces attacking multiple targets (forks)
                score += DetectForks(board);

                // Check for pinned pieces
                score += DetectPins(board);

                // Check for pieces under attack
                score += EvaluateThreatenedPieces(board);
            }
            catch { }

            return score;
        }

        private float DetectForks(ChessBoard board)
        {
            // Simplified fork detection - counts pieces attacking 2+ valuable targets
            float score = 0;
            // Implementation would analyze each piece's attacks
            return score;
        }

        private float DetectPins(ChessBoard board)
        {
            // Simplified pin detection
            float score = 0;
            // Implementation would find pinned pieces
            return score;
        }

        private float EvaluateThreatenedPieces(ChessBoard board)
        {
            // Penalize undefended pieces
            float score = 0;
            // Implementation would analyze hanging pieces
            return score;
        }

        // Evaluate mobility (number of legal moves)
        private float EvaluateMobility(ChessBoard board)
        {
            try
            {
                var legalMoves = GetLegalMovesFromBoard(board);

                // More moves = better position
                float mobilityScore = legalMoves.Count * 2.0f;

                // Bonus for mobility in center
                int centerMoves = 0;
                foreach (var move in legalMoves)
                {
                    if (move.Length >= 4)
                    {
                        int toFile = move[2] - 'a';
                        int toRank = move[3] - '1';
                        if (toFile >= 2 && toFile <= 5 && toRank >= 2 && toRank <= 5)
                            centerMoves++;
                    }
                }
                mobilityScore += centerMoves * 3.0f;

                return mobilityScore;
            }
            catch
            {
                return 0;
            }
        }

        // Evaluate king safety
        private float EvaluateKingSafety(ChessBoard board)
        {
            float score = 0;

            try
            {
                // Find kings
                int whiteKingRank = -1, whiteKingFile = -1;
                int blackKingRank = -1, blackKingFile = -1;

                for (int r = 0; r < 8; r++)
                {
                    for (int f = 0; f < 8; f++)
                    {
                        string piece = board.GetPieceAt(r, f);
                        if (piece == "K") { whiteKingRank = r; whiteKingFile = f; }
                        if (piece == "k") { blackKingRank = r; blackKingFile = f; }
                    }
                }

                // Evaluate pawn shield around king
                if (whiteKingRank >= 0)
                    score += EvaluatePawnShield(board, whiteKingRank, whiteKingFile, true);
                if (blackKingRank >= 0)
                    score -= EvaluatePawnShield(board, blackKingRank, blackKingFile, false);
            }
            catch { }

            return score;
        }

        private float EvaluatePawnShield(ChessBoard board, int kingRank, int kingFile, bool isWhite)
        {
            float safety = 0;
            char pawn = isWhite ? 'P' : 'p';

            // Check for pawns in front of king
            int[] fileOffsets = { -1, 0, 1 };
            foreach (int offset in fileOffsets)
            {
                int f = kingFile + offset;
                if (f < 0 || f >= 8) continue;

                // Check 1-2 squares in front
                for (int rankOffset = 1; rankOffset <= 2; rankOffset++)
                {
                    int r = isWhite ? kingRank + rankOffset : kingRank - rankOffset;
                    if (r < 0 || r >= 8) continue;

                    try
                    {
                        string piece = board.GetPieceAt(r, f);
                        if (!string.IsNullOrEmpty(piece) && piece[0] == pawn)
                        {
                            safety += (rankOffset == 1) ? 15 : 10;
                        }
                    }
                    catch { }
                }
            }

            return safety;
        }

        // Evaluate pawn structure
        private float EvaluatePawnStructure(ChessBoard board)
        {
            float score = 0;

            try
            {
                // Detect doubled pawns (penalty)
                score -= DetectDoubledPawns(board, true) * 20;
                score += DetectDoubledPawns(board, false) * 20;

                // Detect isolated pawns (penalty)
                score -= DetectIsolatedPawns(board, true) * 15;
                score += DetectIsolatedPawns(board, false) * 15;

                // Detect passed pawns (bonus)
                score += DetectPassedPawns(board, true) * 40;
                score -= DetectPassedPawns(board, false) * 40;
            }
            catch { }

            return score;
        }

        private int DetectDoubledPawns(ChessBoard board, bool isWhite)
        {
            int count = 0;
            char pawn = isWhite ? 'P' : 'p';

            for (int file = 0; file < 8; file++)
            {
                int pawnsOnFile = 0;
                for (int rank = 0; rank < 8; rank++)
                {
                    try
                    {
                        string piece = board.GetPieceAt(rank, file);
                        if (!string.IsNullOrEmpty(piece) && piece[0] == pawn)
                            pawnsOnFile++;
                    }
                    catch { }
                }
                if (pawnsOnFile >= 2)
                    count += pawnsOnFile - 1;
            }

            return count;
        }

        private int DetectIsolatedPawns(ChessBoard board, bool isWhite)
        {
            int count = 0;
            char pawn = isWhite ? 'P' : 'p';

            for (int file = 0; file < 8; file++)
            {
                bool hasPawn = false;
                for (int rank = 0; rank < 8; rank++)
                {
                    try
                    {
                        string piece = board.GetPieceAt(rank, file);
                        if (!string.IsNullOrEmpty(piece) && piece[0] == pawn)
                        {
                            hasPawn = true;
                            break;
                        }
                    }
                    catch { }
                }

                if (hasPawn)
                {
                    bool hasNeighbor = false;
                    for (int adjFile = file - 1; adjFile <= file + 1; adjFile += 2)
                    {
                        if (adjFile < 0 || adjFile >= 8) continue;
                        for (int rank = 0; rank < 8; rank++)
                        {
                            try
                            {
                                string piece = board.GetPieceAt(rank, adjFile);
                                if (!string.IsNullOrEmpty(piece) && piece[0] == pawn)
                                {
                                    hasNeighbor = true;
                                    break;
                                }
                            }
                            catch { }
                        }
                    }
                    if (!hasNeighbor)
                        count++;
                }
            }

            return count;
        }

        private int DetectPassedPawns(ChessBoard board, bool isWhite)
        {
            // Simplified passed pawn detection
            return 0; // Would need to check if no enemy pawns block advancement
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
        /// Now uses up to 100 moves of context for deep pattern recognition
        /// </summary>
        private List<string> PredictOpponentMoves(ChessBoard board, List<string> legalMoves, int topK = 5)
        {
            if (brain.GetTensorSize() == 0 || board.moveHistory.Count == 0)
            {
                // No training data - return best heuristic moves
                return legalMoves.Take(topK).ToList();
            }

            // Build context from recent moves (up to 100 moves for deep patterns!)
            int contextSize = Math.Min(100, brain.GetMaxContextWindow());
            Tensor[] context = board.moveHistory
                .TakeLast(contextSize)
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
        /// META-EXPLOITATION: Also checks if position baits opponent into overextension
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
                    float overextensionOpportunity = 0;

                    foreach (string opponentMove in predictedMoves)
                    {
                        ChessBoard testBoard = board.Clone();
                        testBoard.MakeMove(opponentMove);

                        float threatLevel = EvaluatePosition(testBoard);
                        float confidence = GetOpponentMoveConfidence(board, opponentMove);

                        // Weight by prediction confidence
                        opponentThreatScore += threatLevel * confidence;

                        // META-EXPLOITATION: Detect if opponent is likely to overextend
                        // Look for aggressive moves that create tactical vulnerabilities
                        if (IsAggressiveMove(opponentMove) && confidence > 0.7f)
                        {
                            // Check if this creates counter-attack opportunities
                            var ourCounterMoves = GetLegalMovesFromBoard(testBoard);
                            if (ourCounterMoves.Count > 0)
                            {
                                // Evaluate our best counter
                                float bestCounter = float.MinValue;
                                foreach (var counter in ourCounterMoves.Take(3))
                                {
                                    ChessBoard counterBoard = testBoard.Clone();
                                    counterBoard.MakeMove(counter);
                                    float counterEval = EvaluatePosition(counterBoard);
                                    bestCounter = Math.Max(bestCounter, counterEval);
                                }

                                // If our counter is much better than current position, opponent overextended
                                if (bestCounter > threatLevel + 150f)
                                {
                                    overextensionOpportunity += (bestCounter - threatLevel) * confidence;
                                }
                            }
                        }
                    }

                    // Penalize positions where opponent has strong predicted responses
                    baseScore -= opponentThreatScore * 0.3f;

                    // REWARD positions that bait opponent into overextension
                    baseScore += overextensionOpportunity * 0.5f;
                }
            }

            return baseScore;
        }

        /// <summary>
        /// Detect if a move is aggressive (likely to overextend)
        /// </summary>
        private bool IsAggressiveMove(string move)
        {
            if (move.Length < 4) return false;

            // Moves toward center or toward opponent are aggressive
            int toFile = move[2] - 'a';
            int toRank = move[3] - '1';

            // Center squares
            bool towardsCenter = (toFile >= 2 && toFile <= 5) && (toRank >= 2 && toRank <= 5);

            // Deep advances
            bool deepAdvance = toRank >= 5 || toRank <= 2;

            return towardsCenter || deepAdvance;
        }

        /// <summary>
        /// META-EXPLOITATION: Extract patterns where opponent made mistakes (evaluation reversals)
        /// </summary>
        private List<GameExploitationData> ExtractExploitationPatternsFromGame(List<string> moves)
        {
            var patterns = new List<GameExploitationData>();
            if (moves.Count < 10) return patterns;

            // Simulate the game and look for sharp evaluation swings (opponent mistakes)
            var simulatedBoard = new ChessBoard();
            List<float> evaluationHistory = new List<float>();

            for (int i = 0; i < moves.Count; i++)
            {
                if (i >= moves.Count) break;

                // Evaluate position
                float eval = EvaluatePosition(simulatedBoard);
                evaluationHistory.Add(eval);

                // Look for evaluation reversals (opponent overextended/mis-evaluated)
                if (i >= 4 && i < moves.Count - 2)
                {
                    float evalChange = Math.Abs(evaluationHistory[i] - evaluationHistory[i - 2]);

                    // Sharp reversal = opponent made mistake
                    if (evalChange > 200f) 
                    {
                        var exploitData = new GameExploitationData
                        {
                            BoardStateSignature = GetBoardSignature(simulatedBoard),
                            OpponentEvaluationBefore = evaluationHistory[i - 2],
                            OpponentEvaluationAfter = evaluationHistory[i],
                            EvaluationReversal = evalChange,
                            LeadupMoves = moves.Skip(Math.Max(0, i - 4)).Take(4).ToList()
                        };
                        patterns.Add(exploitData);
                    }
                }

                // Make move
                if (!string.IsNullOrEmpty(moves[i]))
                {
                    simulatedBoard.MakeMove(moves[i]);
                }
            }

            return patterns;
        }

        /// <summary>
        /// Learn and reinforce exploitation patterns
        /// </summary>
        private void LearnExploitationPattern(GameExploitationData data)
        {
            // Add to memory
            exploitationMemory.Add(data);
            if (exploitationMemory.Count > MAX_EXPLOITATION_MEMORY)
            {
                exploitationMemory.RemoveAt(0);
            }

            // Update pattern database
            if (exploitationPatterns.ContainsKey(data.BoardStateSignature))
            {
                var pattern = exploitationPatterns[data.BoardStateSignature];
                pattern.Occurrences++;
                pattern.AverageEvaluationReversal = 
                    (pattern.AverageEvaluationReversal * (pattern.Occurrences - 1) + data.EvaluationReversal) 
                    / pattern.Occurrences;
                pattern.OpponentErrorFrequency = pattern.Occurrences / (float)exploitationMemory.Count;
            }
            else
            {
                exploitationPatterns[data.BoardStateSignature] = new OpponentExploitationPattern
                {
                    PatternSignature = data.BoardStateSignature,
                    OpponentErrorFrequency = 1.0f / exploitationMemory.Count,
                    AverageEvaluationReversal = data.EvaluationReversal,
                    Occurrences = 1,
                    SetupMoves = data.LeadupMoves
                };
            }
        }

        /// <summary>
        /// Get simplified board signature for pattern matching
        /// </summary>
        private string GetBoardSignature(ChessBoard board)
        {
            // Create a signature based on piece positions and structure
            // Simplified version - could be enhanced
            try
            {
                return board.GetFEN().Split(' ')[0].GetHashCode().ToString();
            }
            catch
            {
                return "unknown";
            }
        }

        /// <summary>
        /// META-EXPLOITATION: Get exploitation bias for a move
        /// Returns higher values if this move leads to positions where opponent tends to make mistakes
        /// Normalized to 0-100 range
        /// </summary>
        private float GetExploitationBias(ChessBoard board, string move)
        {
            float exploitationScore = 0f;

            // Simulate the move
            var testBoard = board.Clone();
            testBoard.MakeMove(move);
            string resultSignature = GetBoardSignature(testBoard);

            // Check if this position matches known exploitation patterns
            if (exploitationPatterns.ContainsKey(resultSignature))
            {
                var pattern = exploitationPatterns[resultSignature];
                // Weight by how often opponent makes mistakes in this pattern
                // Normalize the reversal value (typically 200-1000 range) to 0-10
                float normalizedReversal = Math.Min(10, pattern.AverageEvaluationReversal / 100.0f);
                exploitationScore = pattern.OpponentErrorFrequency * normalizedReversal * 100;
            }

            // Check similarity to known exploitation patterns using tensor predictions
            if (exploitationPatterns.Count > 0)
            {
                // Find similar positions where opponent struggled
                var similarPatterns = FindSimilarExploitationPatterns(testBoard);
                foreach (var (pattern, similarity) in similarPatterns.Take(3))
                {
                    float normalizedReversal = Math.Min(10, pattern.AverageEvaluationReversal / 100.0f);
                    exploitationScore += similarity * normalizedReversal * 10;
                }
            }

            // Clamp to 0-100 range
            return Math.Max(0, Math.Min(100, exploitationScore));
        }

        /// <summary>
        /// Find exploitation patterns similar to current position
        /// </summary>
        private List<(OpponentExploitationPattern pattern, float similarity)> FindSimilarExploitationPatterns(ChessBoard board)
        {
            var scored = new List<(OpponentExploitationPattern, float)>();
            string currentSig = GetBoardSignature(board);

            foreach (var pattern in exploitationPatterns.Values.OrderByDescending(p => p.AverageEvaluationReversal).Take(20))
            {
                // Simple similarity - could use tensor embeddings for better matching
                float similarity = pattern.Occurrences > 2 ? 0.5f : 0.2f;
                scored.Add((pattern, similarity));
            }

            return scored.OrderByDescending(s => s.Item2).ToList();
        }

        public string GetStatistics()
        {
            var baseStats = brain.GetStatistics();
            var exploitStats = $"\n\n🎯 META-EXPLOITATION STATS:\n" +
                              $"Known opponent weakness patterns: {exploitationPatterns.Count}\n" +
                              $"Exploitation memory: {exploitationMemory.Count} instances\n";

            if (exploitationPatterns.Count > 0)
            {
                var topPatterns = exploitationPatterns.Values
                    .OrderByDescending(p => p.AverageEvaluationReversal * p.Occurrences)
                    .Take(3);

                exploitStats += "\nTop 3 opponent weaknesses:\n";
                int i = 1;
                foreach (var pattern in topPatterns)
                {
                    exploitStats += $"  {i}. Error frequency: {pattern.OpponentErrorFrequency:P0}, " +
                                   $"Avg reversal: {pattern.AverageEvaluationReversal:F0} " +
                                   $"({pattern.Occurrences} times)\n";
                    i++;
                }
            }

            return baseStats + exploitStats;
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
