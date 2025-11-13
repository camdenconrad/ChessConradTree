            private async Task TrainAI()
    {
        try
        {
            const int PHASE1_GAMES = 500;
            const int PHASE2_GAMES = 500;
            const int MAX_MOVES = 200;
            int degree = Math.Max(1, Math.Min(Environment.ProcessorCount, 6));
            int progressBatch = 10;

            statusText.Text = $"Training AI on {PHASE1_GAMES + PHASE2_GAMES} games... Running {degree} workers";
            trainButton.IsEnabled = false;
            newGameButton.IsEnabled = false;

            int gamesCompleted = 0;

            await Task.Run(async () =>
            {
                async Task RunPhaseAsync(int totalGames, bool tensorVsStockfish, string phaseName)
                {
                    await Parallel.ForEachAsync(Enumerable.Range(0, totalGames),
                        new ParallelOptions { MaxDegreeOfParallelism = degree },
                        async (i, ct) =>
                        {
                            using var engineLocal = new StockfishEngine("stockfish");
                            var trainingBoard = new ChessBoard();

                            if (tensorVsStockfish)
                                PlayTensorVsStockfish(trainingBoard, MAX_MOVES, engineLocal);
                            else
                                PlayStockfishVsStockfish(trainingBoard, MAX_MOVES, engineLocal);

                            // Learn serially to keep AI state consistent
                            lock (ai)
                            {
                                ai.LearnFromGame(trainingBoard.moveHistory);
                            }

                            int completed = Interlocked.Increment(ref gamesCompleted);
                            if (completed % progressBatch == 0)
                            {
                                Dispatcher.UIThread.Post(() =>
                                {
                                    int total = PHASE1_GAMES + PHASE2_GAMES;
                                    statusText.Text = $"Training ({phaseName})... {completed}/{total} games";
                                });
                            }

                            await Task.CompletedTask;
                        });
                }

                await RunPhaseAsync(PHASE1_GAMES, tensorVsStockfish: false, phaseName: "Stockfish vs Stockfish");
                await RunPhaseAsync(PHASE2_GAMES, tensorVsStockfish: true, phaseName: "Tensor vs Stockfish");

                // Save model after training
                try
                {
                    lock (ai)
                    {
                        ai.SaveModel(MODEL_FILE_PATH);
                    }
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"✅ Training complete! Model saved to {MODEL_FILE_PATH}";
                    });
                }
                catch (Exception ex)
                {
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"✅ Training complete! (Warning: Failed to save model: {ex.Message})";
                    });
                }
            });

            statsText.Text = ai.GetStatistics();
        }
        catch (Exception ex)
        {
            statusText.Text = $"Training error: {ex.Message}";
        }
        finally
        {
            trainButton.IsEnabled = true;
            newGameButton.IsEnabled = true;
        }
    }
