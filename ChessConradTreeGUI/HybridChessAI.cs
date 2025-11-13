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

            /// <summary>
            /// TENSOR VS TENSOR SELF-PLAY TRAINING
            /// Two tensor-based AIs play against each other to generate high-quality training data
            /// This allows the AI to improve through self-play without external games
            /// </summary>
            public void TrainTensorVsTensor(int numberOfGames, int maxMovesPerGame = 200, int searchDepth = 3, 
                                           Action<int, int, GameOutcome> progressCallback = null)
            {
                Console.WriteLine($"\n🤖 TENSOR VS TENSOR SELF-PLAY TRAINING");
                Console.WriteLine($"Playing {numberOfGames} games with depth {searchDepth}...\n");

                var stopwatch = System.Diagnostics.Stopwatch.StartNew();
                var games = new System.Collections.Concurrent.ConcurrentBag<GameData>();
                int gamesCompleted = 0;
                var lockObj = new object();

                // Play games in parallel for efficiency
                Parallel.For(0, numberOfGames, new ParallelOptions { MaxDegreeOfParallelism = Environment.ProcessorCount }, 
                    gameIndex =>
                {
                    var gameBoard = new ChessBoard();
                    var gameMoves = new List<string>();
                    GameOutcome outcome = GameOutcome.Draw;
                    int moveCount = 0;
                    int drawCounter = 0;

                    // Create two independent AI instances for this game
                    var whiteAI = this; // Use main instance
                    var blackAI = this; // Same instance (shared learning)

                    while (moveCount < maxMovesPerGame)
                    {
                        var legalMoves = GetLegalMovesFromBoard(gameBoard);

                        // Check for game over
                        if (legalMoves.Count == 0)
                        {
                            // Checkmate or stalemate
                            if (IsInCheck(gameBoard))
                            {
                                outcome = gameBoard.IsWhiteTurn ? GameOutcome.BlackWin : GameOutcome.WhiteWin;
                            }
                            else
                            {
                                outcome = GameOutcome.Draw;
                            }
                            break;
                        }

                        // Select move based on whose turn it is
                        string selectedMove;
                        if (gameBoard.IsWhiteTurn)
                        {
                            selectedMove = whiteAI.SelectMoveForTraining(gameBoard, legalMoves, searchDepth);
                        }
                        else
                        {
                            selectedMove = blackAI.SelectMoveForTraining(gameBoard, legalMoves, searchDepth);
                        }

                        if (string.IsNullOrEmpty(selectedMove))
                            break;

                        // Make the move
                        gameMoves.Add(selectedMove);
                        gameBoard.MakeMove(selectedMove);
                        moveCount++;

                        // Check for draw by repetition or insufficient material
                        if (IsDrawByRepetition(gameBoard) || IsInsufficientMaterial(gameBoard))
                        {
                            outcome = GameOutcome.Draw;
                            break;
                        }

                        // Check for draw by 50-move rule (simplified)
                        drawCounter++;
                        if (selectedMove.Contains("x") || selectedMove.Contains("P") || selectedMove.Contains("p"))
                        {
                            drawCounter = 0; // Reset on capture or pawn move
                        }
                        if (drawCounter >= 100) // 50 moves per side
                        {
                            outcome = GameOutcome.Draw;
                            break;
                        }
                    }

                    // Store game data
                    if (gameMoves.Count > 10) // Only learn from games with substance
                    {
                        // Randomly assign perspective (helps with learning both colors)
                        bool learnAsWhite = random.Next(2) == 0;

                        games.Add(new GameData
                        {
                            Moves = gameMoves,
                            Outcome = outcome,
                            WeAreWhite = learnAsWhite
                        });
                    }

                    // Progress reporting
                    lock (lockObj)
                    {
                        gamesCompleted++;
                        if (progressCallback != null)
                        {
                            progressCallback(gamesCompleted, numberOfGames, outcome);
                        }
                        else if (gamesCompleted % 10 == 0 || gamesCompleted == numberOfGames)
                        {
                            Console.WriteLine($"  Progress: {gamesCompleted}/{numberOfGames} games " +
                                            $"({outcome}, {gameMoves.Count} moves)");
                        }
                    }
                });

                stopwatch.Stop();

                // Learn from all generated games
                Console.WriteLine($"\n✅ Self-play complete in {stopwatch.ElapsedMilliseconds}ms");
                Console.WriteLine($"Generated {games.Count} training games");

                if (games.Count > 0)
                {
                    var gamesList = games.ToList();
                    var stats = new { 
                        WhiteWins = gamesList.Count(g => g.Outcome == GameOutcome.WhiteWin),
                        BlackWins = gamesList.Count(g => g.Outcome == GameOutcome.BlackWin),
                        Draws = gamesList.Count(g => g.Outcome == GameOutcome.Draw)
                    };

                    Console.WriteLine($"Results: White: {stats.WhiteWins}, Black: {stats.BlackWins}, Draws: {stats.Draws}");
                    Console.WriteLine($"\n📚 Learning from self-play games...");

                    BatchLearnFromGames(gamesList);
                }
            }

            /// <summary>
            /// Check if king is in check (simplified version for self-play)
            /// </summary>
            private bool IsInCheck(ChessBoard board)
            {
                // This is a simplified implementation
                // In production, you'd want to use Stockfish or proper check detection
                try
                {
                    var legalMoves = GetLegalMovesFromBoard(board);
                    return legalMoves.Count == 0; // Simplified
                }
                catch
                {
                    return false;
                }
            }

            /// <summary>
            /// Check for draw by repetition (simplified)
            /// </summary>
            private bool IsDrawByRepetition(ChessBoard board)
            {
                if (board.moveHistory.Count < 8) return false;

                try
                {
                    string currentFen = board.GetFEN().Split(' ')[0];
                    int repetitions = 0;

                    // Check last 20 positions for threefold repetition
                    var recentPositions = new List<string>();
                    var testBoard = new ChessBoard();

                    foreach (var move in board.moveHistory.TakeLast(20))
                    {
                        recentPositions.Add(testBoard.GetFEN().Split(' ')[0]);
                        testBoard.MakeMove(move);
                    }

                    repetitions = recentPositions.Count(fen => fen == currentFen);
                    return repetitions >= 3;
                }
                catch
                {
                    return false;
                }
            }

            /// <summary>
            /// Check for insufficient material to checkmate
            /// </summary>
            private bool IsInsufficientMaterial(ChessBoard board)
            {
                try
                {
                    string fen = board.GetFEN().Split(' ')[0];
                    int pieceCount = fen.Count(c => char.IsLetter(c) && c != 'K' && c != 'k');

                    // King vs King
                    if (pieceCount == 0) return true;

                    // King + minor piece vs King
                    if (pieceCount == 1)
                    {
                        return fen.Contains('N') || fen.Contains('n') || 
                               fen.Contains('B') || fen.Contains('b');
                    }

                    return false;
                }
                catch
                {
                    return false;
                }
            }
