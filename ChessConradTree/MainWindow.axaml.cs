
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Markup.Xaml;
using Avalonia.Media;
using Avalonia.Input;
using Avalonia.Threading;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using System.Linq;
using System.Text.RegularExpressions;
using Avalonia;
using System.IO;

namespace ChessConradTreeGUI
{
    public partial class MainWindow : Window
    {
        private ChessBoard board;
        private HybridChessAI ai;
        private StockfishEngine? engine;
        private Canvas chessCanvas;
        private TextBlock statusText;
        private TextBlock statsText;
        private Button newGameButton;
        private Button trainButton;
        private string? selectedSquare;
        private const int SQUARE_SIZE = 70;
        private const string MODEL_FILE_PATH = "chess_ai_model.json";

        private CancellationTokenSource? matchCts;

        public MainWindow()
        {
            InitializeComponent();
            board = new ChessBoard();
            ai = new HybridChessAI();

            // Try to load existing model
            if (File.Exists(MODEL_FILE_PATH))
            {
                try
                {
                    ai.LoadModel(MODEL_FILE_PATH);
                    Console.WriteLine("Model loaded from disk");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Failed to load model: {ex.Message}");
                }
            }

            BuildUI();
            DrawBoard();
        }

        private void InitializeComponent()
        {
            AvaloniaXamlLoader.Load(this);
        }

        private void BuildUI()
        {
            Width = 1000;
            Height = 750;
            Title = "Conrad Chess AI - Tensor Training & Competition";
            MinWidth = 900;
            MinHeight = 700;

            var mainGrid = new Grid
            {
                Background = new SolidColorBrush(Color.FromRgb(30, 30, 35)),
                ColumnDefinitions =
                {
                    new ColumnDefinition { Width = new GridLength(1, GridUnitType.Auto) },
                    new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) }
                },
                Margin = new Thickness(0)
            };

            // Left panel - Chess board
            var boardPanel = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(40, 40, 45)),
                CornerRadius = new CornerRadius(12),
                Margin = new Thickness(20),
                Padding = new Thickness(20)
            };

            var boardContainer = new StackPanel();

            var titleBlock = new TextBlock
            {
                Text = "♔ Conrad Chess AI ♚",
                FontSize = 28,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center,
                Margin = new Thickness(0, 0, 0, 20)
            };
            boardContainer.Children.Add(titleBlock);

            var boardBorder = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(60, 60, 65)),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(10)
            };

            chessCanvas = new Canvas
            {
                Width = SQUARE_SIZE * 8,
                Height = SQUARE_SIZE * 8,
                Background = Brushes.Transparent,
                IsHitTestVisible = false
            };
            boardBorder.Child = chessCanvas;
            boardContainer.Children.Add(boardBorder);

            statusText = new TextBlock
            {
                Text = "Ready. Train AI first, then watch it compete!",
                FontSize = 14,
                Foreground = new SolidColorBrush(Color.FromRgb(180, 180, 190)),
                HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center,
                Margin = new Thickness(0, 15, 0, 0),
                TextWrapping = TextWrapping.Wrap,
                MaxWidth = SQUARE_SIZE * 8
            };
            boardContainer.Children.Add(statusText);

            boardPanel.Child = boardContainer;
            Grid.SetColumn(boardPanel, 0);
            mainGrid.Children.Add(boardPanel);

            // Right panel
            var rightPanel = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(40, 40, 45)),
                CornerRadius = new CornerRadius(12),
                Margin = new Thickness(0, 20, 20, 20),
                Padding = new Thickness(25)
            };

            var rightStack = new StackPanel { Spacing = 20 };

            var controlsTitle = new TextBlock
            {
                Text = "⚙ Controls",
                FontSize = 20,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                Margin = new Thickness(0, 0, 0, 10)
            };
            rightStack.Children.Add(controlsTitle);

            trainButton = CreateStyledButton("🧠 Train AI", Color.FromRgb(130, 70, 255));
            trainButton.Click += async (s, e) => await TrainAI();
            rightStack.Children.Add(trainButton);

            newGameButton = CreateStyledButton("▶ Play Match: Tensor AI vs Stockfish", Color.FromRgb(70, 130, 255));
            newGameButton.Click += async (s, e) => await StartCompetitionMatch();
            rightStack.Children.Add(newGameButton);

            var resetButton = CreateStyledButton("🔄 Reset Board", Color.FromRgb(255, 100, 70));
            resetButton.Click += (s, e) => ResetBoard();
            rightStack.Children.Add(resetButton);

            var stopButton = CreateStyledButton("⏹ Stop Match", Color.FromRgb(200, 80, 80));
            stopButton.Click += (s, e) => CancelMatch();
            rightStack.Children.Add(stopButton);

            var divider = new Border
            {
                Height = 2,
                Background = new SolidColorBrush(Color.FromRgb(60, 60, 65)),
                Margin = new Thickness(0, 10, 0, 10)
            };
            rightStack.Children.Add(divider);

            var statsTitle = new TextBlock
            {
                Text = "📊 AI Statistics",
                FontSize = 20,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                Margin = new Thickness(0, 0, 0, 10)
            };
            rightStack.Children.Add(statsTitle);

            var statsScroll = new ScrollViewer
            {
                MaxHeight = 300,
                HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled
            };

            statsText = new TextBlock
            {
                Text = "AI not trained yet.\n\nClick 'Train AI' to teach the tensor network from 100 games.",
                FontSize = 13,
                Foreground = new SolidColorBrush(Color.FromRgb(160, 160, 170)),
                TextWrapping = TextWrapping.Wrap,
                LineHeight = 20
            };
            statsScroll.Content = statsText;
            rightStack.Children.Add(statsScroll);

            var infoBox = new Border
            {
                Background = new SolidColorBrush(Color.FromRgb(50, 50, 60)),
                CornerRadius = new CornerRadius(8),
                Padding = new Thickness(15),
                Margin = new Thickness(0, 10, 0, 0)
            };

            var infoText = new TextBlock
            {
                Text = "💡 Training Strategy:\n\n" +
                       "Phase 1: 50 games Stockfish vs Stockfish\n" +
                       "  → Learns optimal chess play\n\n" +
                       "Phase 2: 50 games Tensor vs Stockfish\n" +
                       "  → Learns how Stockfish attacks\n" +
                       "  → Builds defensive patterns\n\n" +
                       "Then compete to see progress!",
                FontSize = 12,
                Foreground = new SolidColorBrush(Color.FromRgb(140, 140, 150)),
                TextWrapping = TextWrapping.Wrap,
                LineHeight = 18
            };
            infoBox.Child = infoText;
            rightStack.Children.Add(infoBox);

            rightPanel.Child = rightStack;
            Grid.SetColumn(rightPanel, 1);
            mainGrid.Children.Add(rightPanel);

            var divider2 = new Border
            {
                Height = 2,
                Background = new SolidColorBrush(Color.FromRgb(60, 60, 65)),
                Margin = new Thickness(0, 10, 0, 10)
            };
            rightStack.Children.Add(divider2);

            var modelTitle = new TextBlock
            {
                Text = "💾 Model Management",
                FontSize = 20,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                Margin = new Thickness(0, 0, 0, 10)
            };
            rightStack.Children.Add(modelTitle);

            var saveButton = CreateStyledButton("💾 Save Model", Color.FromRgb(100, 150, 100));
            saveButton.Click += (s, e) =>
            {
                try
                {
                    ai.SaveModel(MODEL_FILE_PATH);
                    statusText.Text = $"✅ Model saved to {MODEL_FILE_PATH}";
                }
                catch (Exception ex)
                {
                    statusText.Text = $"❌ Failed to save model: {ex.Message}";
                }
            };
            rightStack.Children.Add(saveButton);

            var loadButton = CreateStyledButton("📂 Load Model", Color.FromRgb(100, 150, 100));
            loadButton.Click += (s, e) =>
            {
                try
                {
                    if (ai.ModelExists(MODEL_FILE_PATH))
                    {
                        ai.LoadModel(MODEL_FILE_PATH);
                        statusText.Text = $"✅ Model loaded from {MODEL_FILE_PATH}";
                        statsText.Text = ai.GetStatistics();
                    }
                    else
                    {
                        statusText.Text = $"❌ Model file not found: {MODEL_FILE_PATH}";
                    }
                }
                catch (Exception ex)
                {
                    statusText.Text = $"❌ Failed to load model: {ex.Message}";
                }
            };
            rightStack.Children.Add(loadButton);

            Content = mainGrid;
        }

        private Button CreateStyledButton(string text, Color color)
        {
            var button = new Button
            {
                Content = text,
                Height = 45,
                FontSize = 14,
                FontWeight = FontWeight.SemiBold,
                Foreground = Brushes.White,
                Background = new SolidColorBrush(color),
                CornerRadius = new CornerRadius(8),
                HorizontalContentAlignment = Avalonia.Layout.HorizontalAlignment.Center
            };
            return button;
        }

        private void DrawBoard()
        {
            chessCanvas.Children.Clear();

            var lightSquare = Color.FromRgb(240, 217, 181);
            var darkSquare = Color.FromRgb(181, 136, 99);

            for (int rank = 0; rank < 8; rank++)
            {
                for (int file = 0; file < 8; file++)
                {
                    var isLight = (rank + file) % 2 == 0;
                    var square = new Border
                    {
                        Width = SQUARE_SIZE,
                        Height = SQUARE_SIZE,
                        Background = new SolidColorBrush(isLight ? lightSquare : darkSquare),
                        BorderBrush = new SolidColorBrush(Color.FromRgb(140, 110, 80)),
                        BorderThickness = new Thickness(0.5)
                    };

                    Canvas.SetLeft(square, file * SQUARE_SIZE);
                    Canvas.SetTop(square, (7 - rank) * SQUARE_SIZE);
                    chessCanvas.Children.Add(square);

                    string piece = board.GetPieceAt(rank, file);
                    if (!string.IsNullOrEmpty(piece))
                    {
                        var shadowText = new TextBlock
                        {
                            Text = GetPieceSymbol(piece),
                            FontSize = 48,
                            FontWeight = FontWeight.Bold,
                            Foreground = new SolidColorBrush(Color.FromArgb(40, 0, 0, 0)),
                            TextAlignment = Avalonia.Media.TextAlignment.Center,
                            Width = SQUARE_SIZE,
                            Height = SQUARE_SIZE,
                            VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center,
                            HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center
                        };
                        Canvas.SetLeft(shadowText, file * SQUARE_SIZE + 2);
                        Canvas.SetTop(shadowText, (7 - rank) * SQUARE_SIZE + 2);
                        chessCanvas.Children.Add(shadowText);

                        var isWhitePiece = char.IsUpper(piece[0]);
                        var pieceText = new TextBlock
                        {
                            Text = GetPieceSymbol(piece),
                            FontSize = 48,
                            FontWeight = FontWeight.Bold,
                            Foreground = new SolidColorBrush(
                                isWhitePiece ? Color.FromRgb(255, 255, 255) : Color.FromRgb(30, 30, 30)
                            ),
                            TextAlignment = Avalonia.Media.TextAlignment.Center,
                            Width = SQUARE_SIZE,
                            Height = SQUARE_SIZE,
                            VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center,
                            HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center
                        };
                        Canvas.SetLeft(pieceText, file * SQUARE_SIZE);
                        Canvas.SetTop(pieceText, (7 - rank) * SQUARE_SIZE);
                        chessCanvas.Children.Add(pieceText);
                    }
                }
            }

            for (int i = 0; i < 8; i++)
            {
                var fileLabel = new TextBlock
                {
                    Text = ((char)('a' + i)).ToString(),
                    FontSize = 11,
                    FontWeight = FontWeight.Bold,
                    Foreground = new SolidColorBrush(Color.FromRgb(100, 100, 110))
                };
                Canvas.SetLeft(fileLabel, i * SQUARE_SIZE + SQUARE_SIZE - 15);
                Canvas.SetTop(fileLabel, 8 * SQUARE_SIZE - 18);
                chessCanvas.Children.Add(fileLabel);

                var rankLabel = new TextBlock
                {
                    Text = (i + 1).ToString(),
                    FontSize = 11,
                    FontWeight = FontWeight.Bold,
                    Foreground = new SolidColorBrush(Color.FromRgb(100, 100, 110))
                };
                Canvas.SetLeft(rankLabel, 5);
                Canvas.SetTop(rankLabel, (7 - i) * SQUARE_SIZE + 5);
                chessCanvas.Children.Add(rankLabel);
            }
        }

        private string GetPieceSymbol(string piece)
        {
            return piece switch
            {
                "K" => "♔", "Q" => "♕", "R" => "♖", "B" => "♗", "N" => "♘", "P" => "♙",
                "k" => "♚", "q" => "♛", "r" => "♜", "b" => "♝", "n" => "♞", "p" => "♟",
                _ => ""
            };
        }

        private async Task TrainAI()
{
    try
    {
        statusText.Text = "Training AI on 100 games... This will take a few minutes.";
        trainButton.IsEnabled = false;
        newGameButton.IsEnabled = false;

        int gamesCompleted = 0;
        await Task.Run(() =>
        {
            if (engine == null)
            {
                engine = new StockfishEngine("stockfish");
            }

            // Train with 50
            // Stockfish vs Stockfish games (learn optimal play)
            for (int i = 0; i < 5; i++)
            {
                var trainingBoard = new ChessBoard();
                PlayStockfishVsStockfish(trainingBoard, 200);
                ai.LearnFromGame(trainingBoard.moveHistory);
                gamesCompleted = i + 1;

                if ((i + 1) % 10 == 0)
                {
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"Training (Stockfish vs Stockfish)... {gamesCompleted}/10 games";
                    });
                }
            }

            // Train with 50 Tensor vs Stockfish games (learn how Stockfish attacks us)
            for (int i = 0; i < 50; i++)
            {
                var trainingBoard = new ChessBoard();
                PlayTensorVsStockfish(trainingBoard, 200);
                ai.LearnFromGame(trainingBoard.moveHistory);
                gamesCompleted = 50 + i + 1;

                if ((i + 1) % 10 == 0)
                {
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"Training (Tensor vs Stockfish)... {gamesCompleted}/10 games";
                    });
                }
            }

            // Save model after training
            try
            {
                ai.SaveModel(MODEL_FILE_PATH);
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


        /// <summary>
        /// Stockfish vs Stockfish training game - learns optimal chess play
        /// </summary>
        private void PlayStockfishVsStockfish(ChessBoard trainingBoard, int maxMoves)
        {
            if (engine == null) return;

            for (int i = 0; i < maxMoves; i++)
            {
                var legalMoves = engine.GetLegalMoves(trainingBoard);
                if (legalMoves.Count == 0) break;

                // Both sides use Stockfish at varying depths for diversity
                int depth = (i % 2 == 0) ? 6 : 5;
                string move = engine.GetBestMove(trainingBoard, depth);

                if (!string.IsNullOrEmpty(move) && move != "(none)")
                    trainingBoard.MakeMove(move);
                else
                    break;
            }
        }

        /// <summary>
        /// Tensor AI vs Stockfish training game - learns how Stockfish attacks and defends
        /// </summary>
        private void PlayTensorVsStockfish(ChessBoard trainingBoard, int maxMoves)
        {
            if (engine == null) return;

            for (int i = 0; i < maxMoves; i++)
            {
                var legalMoves = engine.GetLegalMoves(trainingBoard);
                if (legalMoves.Count == 0) break;

                string move;

                if (trainingBoard.WhiteToMove)
                {
                    // Tensor AI plays White
                    move = ai.SelectMove(trainingBoard, legalMoves, depth: 3);

                    // If AI fails to select, fallback to random
                    if (string.IsNullOrEmpty(move))
                        move = legalMoves[new Random().Next(legalMoves.Count)];
                }
                else
                {
                    // Stockfish plays Black - use good depth to challenge the AI
                    move = engine.GetBestMove(trainingBoard, 7);
                }

                if (!string.IsNullOrEmpty(move) && move != "(none)")
                    trainingBoard.MakeMove(move);
                else
                    break;
            }
        }

        // Old method removed - replaced by the two new methods above
        private void PlayTrainingGame(ChessBoard trainingBoard, int maxMoves)
        {
            // This method is now deprecated - keeping for compatibility
            PlayStockfishVsStockfish(trainingBoard, maxMoves);
        }

        private async Task StartCompetitionMatch()
        {
            CancelMatch();
            matchCts = new CancellationTokenSource();
            var ct = matchCts.Token;

            newGameButton.IsEnabled = false;
        }
    }

    private bool ShouldLoopPlay()
    {
        return loopPlayCheckBox?.IsChecked == true;
    }

    private async Task HandleGameCompletion()
    {
        if (ShouldLoopPlay())
        {
            // Wait a brief moment before restarting
            await Task.Delay(500);

            // Start a new game automatically
            if (newGameButton?.IsEnabled == true)
            {
                // Restart the game
                await StartNewGame();
            }
        }
    }

    private async Task StartNewGame()
    {
        // Reset the board and start a new game
        // This method should contain your game initialization logic
        board.Reset();
        DrawBoard();

        // If you have auto-play logic, trigger it here
        // This will depend on your existing game flow
    }
            trainButton.IsEnabled = false;

            try
            {
                if (engine == null)
                    engine = new StockfishEngine("stockfish");

                board.Reset();
                DrawBoard();

                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    statusText.Text = "🏁 Match started: Tensor AI (White) vs Stockfish (Black)";
                });

                const int MAX_MOVES = 300;
                int moveCount = 0;
                string winner = "Draw";

                while (!ct.IsCancellationRequested && moveCount < MAX_MOVES)
                {
                    var legalMoves = engine.GetLegalMoves(board);
                    if (legalMoves.Count == 0)
                    {
                        winner = board.WhiteToMove ? "Stockfish (Black)" : "Tensor AI (White)";
                        await Dispatcher.UIThread.InvokeAsync(() =>
                        {
                            statusText.Text = $"🏆 GAME OVER! Winner: {winner} (checkmate/stalemate)";
                        });
                        break;
                    }

                    string move;
                    if (board.WhiteToMove)
                    {
                        // Tensor AI plays White
                        move = ai.SelectMove(board, legalMoves, depth: 3);
                        if (string.IsNullOrEmpty(move))
                            move = legalMoves[0];

                        await Dispatcher.UIThread.InvokeAsync(() =>
                        {
                            statusText.Text = $"Move {moveCount + 1}: White (Tensor) → {move}";
                        });
                    }
                    else
                    {
                        // Stockfish plays Black
                        move = engine.GetBestMove(board, 8);
                        if (string.IsNullOrEmpty(move) || move == "(none)")
                        {
                            winner = "Tensor AI (White)";
                            await Dispatcher.UIThread.InvokeAsync(() =>
                            {
                                statusText.Text = $"🏆 GAME OVER! Winner: {winner} (Stockfish resigned)";
                            });
                            break;
                        }

                        await Dispatcher.UIThread.InvokeAsync(() =>
                        {
                            statusText.Text = $"Move {moveCount + 1}: Black (Stockfish) → {move}";
                        });
                    }

                    board.MakeMove(move);
                    moveCount++;

                    await Dispatcher.UIThread.InvokeAsync(() =>
                    {
                        DrawBoard();
                        statsText.Text = ai.GetStatistics();
                    });

                    await Task.Delay(200, ct);
                }

                if (moveCount >= MAX_MOVES && !ct.IsCancellationRequested)
                {
                    await Dispatcher.UIThread.InvokeAsync(() =>
                    {
                        statusText.Text = $"🏁 Match finished: Draw (max moves reached). Total moves: {moveCount}";
                    });
                }
                else if (!ct.IsCancellationRequested && winner != "Draw")
                {
                    await Dispatcher.UIThread.InvokeAsync(() =>
                    {
                        statsText.Text = $"🏆 WINNER: {winner}\n\nTotal moves: {moveCount}\n\n" + ai.GetStatistics();
                    });
                }
            }
            catch (OperationCanceledException)
            {
                await Dispatcher.UIThread.InvokeAsync(() => statusText.Text = "⏹ Match cancelled.");
            }
            catch (Exception ex)
            {
                await Dispatcher.UIThread.InvokeAsync(() => statusText.Text = $"Error: {ex.Message}");
            }
            finally
            {
                newGameButton.IsEnabled = true;
                trainButton.IsEnabled = true;
                matchCts = null;
            }
        }

        private void CancelMatch()
        {
            if (matchCts != null && !matchCts.IsCancellationRequested)
                matchCts.Cancel();
        }

        private void ResetBoard()
        {
            CancelMatch();
            board.Reset();
            selectedSquare = null;
            DrawBoard();
            statusText.Text = "Board reset. Train AI and start a new match!";
        }
    }

    public class StockfishEngine
    {
        private Process process;

        public StockfishEngine(string stockfishPath)
        {
            process = new Process
            {
                StartInfo = new ProcessStartInfo
                {
                    FileName = stockfishPath,
                    UseShellExecute = false,
                    RedirectStandardInput = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                }
            };

            process.Start();
            SendCommand("uci");
            WaitForResponse("uciok");
            SendCommand("isready");
            WaitForResponse("readyok");
        }

        public string GetBestMove(ChessBoard board, int depth = 10)
        {
            string positionCmd = "position startpos";
            if (board.moveHistory.Count > 0)
                positionCmd += " moves " + string.Join(" ", board.moveHistory);

            SendCommand(positionCmd);
            SendCommand($"go depth {depth}");

            string response = "";
            while (true)
            {
                response = process.StandardOutput.ReadLine() ?? "";
                if (string.IsNullOrEmpty(response)) continue;
                if (response.StartsWith("bestmove")) break;
            }

            if (response.StartsWith("bestmove"))
            {
                string[] parts = response.Split(' ');
                if (parts.Length > 1)
                    return parts[1].Trim();
            }
            return "";
        }

        public List<string> GetLegalMoves(ChessBoard board)
        {
            var moves = new List<string>();
            string positionCmd = "position startpos";
            if (board.moveHistory.Count > 0)
                positionCmd += " moves " + string.Join(" ", board.moveHistory);

            SendCommand(positionCmd);
            SendCommand("go perft 1");

            var regex = new Regex(@"^([a-h][1-8][a-h][1-8][qrbn]?)\s*:\s*\d+", RegexOptions.IgnoreCase);
            DateTime start = DateTime.UtcNow;

            while (true)
            {
                string? line = process.StandardOutput.ReadLine();
                if (string.IsNullOrEmpty(line))
                {
                    if ((DateTime.UtcNow - start).TotalMilliseconds > 500) break;
                    continue;
                }

                line = line.Trim();
                if (line.Length == 0) continue;

                if (line.StartsWith("Nodes searched", StringComparison.OrdinalIgnoreCase) ||
                    line.StartsWith("perft", StringComparison.OrdinalIgnoreCase) ||
                    line.StartsWith("Total", StringComparison.OrdinalIgnoreCase))
                    break;

                var m = regex.Match(line);
                if (m.Success)
                {
                    var mv = m.Groups[1].Value;
                    if (!string.IsNullOrEmpty(mv))
                        moves.Add(mv);
                }

                if ((DateTime.UtcNow - start).TotalSeconds > 2) break;
            }

            return moves;
        }

        private void SendCommand(string command)
        {
            process.StandardInput.WriteLine(command);
            process.StandardInput.Flush();
        }

        private void WaitForResponse(string expected)
        {
            string? line;
            while ((line = process.StandardOutput.ReadLine()) != null)
            {
                if (line.Contains(expected)) break;
            }
        }
    }
}