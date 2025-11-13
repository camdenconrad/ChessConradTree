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
    // Training level configuration
    public class TrainingLevel
    {
        public string Name { get; set; }
        public int Skill { get; set; }
        public int Depth { get; set; }
        public int? TimeMs { get; set; }
        public float Weight { get; set; }

        public TrainingLevel(string name, int skill, int depth, int? timeMs = null, float weight = 1.0f)
        {
            Name = name;
            Skill = skill;
            Depth = depth;
            TimeMs = timeMs;
            Weight = weight;
        }
    }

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
        private ToggleButton loopPlayToggle;
        private string? selectedSquare;
        private const int SQUARE_SIZE = 70;
        private const string MODEL_FILE_PATH = "chess_ai_model.dat";
        private const string MODEL_FILE_PATH_OLD = "chess_ai_model.json";

        private CancellationTokenSource? matchCts;
        private CancellationTokenSource? trainingCts;
        private System.Diagnostics.Stopwatch trainingStopwatch;

        public MainWindow()
        {
            InitializeComponent();
            board = new ChessBoard();
            ai = new HybridChessAI();

            // Try to load existing model - check both formats
            string modelPath = null;

            if (File.Exists(MODEL_FILE_PATH))
            {
                modelPath = MODEL_FILE_PATH;
            }
            else if (File.Exists(MODEL_FILE_PATH_OLD))
            {
                Console.WriteLine("Found old JSON format model, will convert on next save");
                modelPath = MODEL_FILE_PATH_OLD;
            }

            if (modelPath != null)
            {
                try
                {
                    ai.LoadModel(modelPath);
                    Console.WriteLine($"Model loaded from {modelPath}");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Failed to load model: {ex.Message}");
                }
            }
            else
            {
                Console.WriteLine("No existing model found - train AI to create one");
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
            Height = 800;
            Title = "RepliKate Chess AI - Tensor Training & Competition";
            MinWidth = 900;
            MinHeight = 750;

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
                Text = "♔ RepliKate Chess AI ♚",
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

            var scrollViewer = new ScrollViewer
            {
                VerticalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Auto,
                HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled
            };

            var rightStack = new StackPanel { Spacing = 15 };

            var controlsTitle = new TextBlock
            {
                Text = "⚙ Controls",
                FontSize = 20,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                Margin = new Thickness(0, 0, 0, 10)
            };
            rightStack.Children.Add(controlsTitle);

            // Loop Play as a toggle button
            loopPlayToggle = new ToggleButton
            {
                Content = "♻️ Loop Play",
                Height = 40,
                FontSize = 14,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230)),
                Background = new SolidColorBrush(Color.FromRgb(90, 90, 120)),
                CornerRadius = new CornerRadius(8),
                Margin = new Thickness(0, 0, 0, 10),
                Padding = new Thickness(5),
                Cursor = new Cursor(StandardCursorType.Hand)
            };
            loopPlayToggle.IsChecked = false;
            UpdateLoopPlayToggleVisual(false);
            loopPlayToggle.Checked += (_, __) => UpdateLoopPlayToggleVisual(true);
            loopPlayToggle.Unchecked += (_, __) => UpdateLoopPlayToggleVisual(false);

            ToolTip.SetTip(loopPlayToggle, "Loop Play: OFF – Click to enable auto-restart of games");
            rightStack.Children.Add(loopPlayToggle);

            trainButton = CreateStyledButton("🧠 Train AI (200 Games)", Color.FromRgb(130, 70, 255));
            trainButton.Click += async (s, e) => await TrainAI();
            rightStack.Children.Add(trainButton);

            var trainTimeButton = CreateStyledButton("⏱️ Train AI (4 Hours)", Color.FromRgb(100, 70, 200));
            trainTimeButton.Click += async (s, e) => await TrainAIForTime(TimeSpan.FromHours(4));
            rightStack.Children.Add(trainTimeButton);

            var trainCustomButton = CreateStyledButton("⏱️ Train AI (Custom Time)", Color.FromRgb(80, 60, 180));
            trainCustomButton.Click += async (s, e) => await ShowCustomTrainingDialog();
            rightStack.Children.Add(trainCustomButton);

            var stopTrainingButton = CreateStyledButton("⏹ Stop Training", Color.FromRgb(180, 60, 60));
            stopTrainingButton.Click += (s, e) => CancelTraining();
            rightStack.Children.Add(stopTrainingButton);

            newGameButton = CreateStyledButton("▶ Play Match: AI vs Stockfish", Color.FromRgb(70, 130, 255));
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
                MaxHeight = 250,
                HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled
            };

            statsText = new TextBlock
            {
                Text = "AI not trained yet.\n\nClick 'Train AI' to teach the tensor network from games.",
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
                Text = "💡 Progressive Training:\n\n" +
                       "Phase 1: Build Confidence (25%)\n" +
                       "  → Easy opponents\n" +
                       "  → Learn basic tactics\n\n" +
                       "Phase 2: Mixed Difficulty (40%)\n" +
                       "  → Balanced opponents\n" +
                       "  → Learn adaptability\n\n" +
                       "Phase 3: Advanced (35%)\n" +
                       "  → Strong opponents\n" +
                       "  → Master strategic play\n\n" +
                       "Time-based training runs continuously\n" +
                       "and auto-saves every 10 games!",
                FontSize = 11,
                Foreground = new SolidColorBrush(Color.FromRgb(140, 140, 150)),
                TextWrapping = TextWrapping.Wrap,
                LineHeight = 16
            };
            infoBox.Child = infoText;
            rightStack.Children.Add(infoBox);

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

                    if (File.Exists(MODEL_FILE_PATH_OLD))
                    {
                        try
                        {
                            File.Delete(MODEL_FILE_PATH_OLD);
                            Console.WriteLine("Deleted old JSON format model");
                        }
                        catch { }
                    }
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
                    string modelPath = null;

                    if (File.Exists(MODEL_FILE_PATH))
                    {
                        modelPath = MODEL_FILE_PATH;
                    }
                    else if (File.Exists(MODEL_FILE_PATH_OLD))
                    {
                        modelPath = MODEL_FILE_PATH_OLD;
                    }

                    if (modelPath != null)
                    {
                        ai.LoadModel(modelPath);
                        statusText.Text = $"✅ Model loaded from {modelPath}";
                        statsText.Text = ai.GetStatistics();
                    }
                    else
                    {
                        statusText.Text = $"❌ No model file found (checked {MODEL_FILE_PATH} and {MODEL_FILE_PATH_OLD})";
                    }
                }
                catch (Exception ex)
                {
                    statusText.Text = $"❌ Failed to load model: {ex.Message}";
                }
            };
            rightStack.Children.Add(loadButton);

            scrollViewer.Content = rightStack;
            rightPanel.Child = scrollViewer;
            Grid.SetColumn(rightPanel, 1);
            mainGrid.Children.Add(rightPanel);

            Content = mainGrid;
        }

        private Button CreateStyledButton(string text, Color color)
        {
            var button = new Button
            {
                Content = text,
                Height = 40,
                FontSize = 13,
                FontWeight = FontWeight.SemiBold,
                Foreground = Brushes.White,
                Background = new SolidColorBrush(color),
                CornerRadius = new CornerRadius(8),
                HorizontalContentAlignment = Avalonia.Layout.HorizontalAlignment.Center
            };
            return button;
        }

        private void UpdateLoopPlayToggleVisual(bool isOn)
        {
            if (loopPlayToggle == null) return;

            var onBg = Color.FromRgb(60, 160, 90);
            var offBg = Color.FromRgb(90, 90, 120);

            loopPlayToggle.Background = new SolidColorBrush(isOn ? onBg : offBg);
            loopPlayToggle.Foreground = isOn
                ? Brushes.White
                : new SolidColorBrush(Color.FromRgb(220, 220, 230));

            loopPlayToggle.Content = isOn ? "♻️ Loop Play: ON" : "♻️ Loop Play: OFF";
            ToolTip.SetTip(loopPlayToggle, isOn
                ? "Loop Play: ON – Click to disable auto-restart of games"
                : "Loop Play: OFF – Click to enable auto-restart of games");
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

        private TrainingLevel SelectTrainingLevel(int phase)
        {
            var levels = new List<TrainingLevel>();

            // OPTIMIZED FOR SPEED: Reduced depths and time limits for faster training
            if (phase == 1)
            {
                levels.Add(new TrainingLevel("Beginner", 3, 5, 50, weight: 0.60f));
                levels.Add(new TrainingLevel("Easy", 5, 8, 100, weight: 0.30f));
                levels.Add(new TrainingLevel("Medium", 8, 10, 150, weight: 0.10f));
            }
            else if (phase == 2)
            {
                levels.Add(new TrainingLevel("Beginner", 3, 5, 50, weight: 0.20f));
                levels.Add(new TrainingLevel("Easy", 5, 8, 100, weight: 0.20f));
                levels.Add(new TrainingLevel("Medium", 8, 10, 150, weight: 0.20f));
                levels.Add(new TrainingLevel("Intermediate", 10, 12, 200, weight: 0.20f));
                levels.Add(new TrainingLevel("Advanced", 12, 15, 300, weight: 0.15f));
                levels.Add(new TrainingLevel("Expert", 15, 18, 500, weight: 0.05f));
            }
            else
            {
                levels.Add(new TrainingLevel("Easy", 5, 8, 100, weight: 0.10f));
                levels.Add(new TrainingLevel("Medium", 8, 10, 150, weight: 0.15f));
                levels.Add(new TrainingLevel("Intermediate", 10, 12, 200, weight: 0.25f));
                levels.Add(new TrainingLevel("Advanced", 12, 15, 300, weight: 0.30f));
                levels.Add(new TrainingLevel("Expert", 15, 18, 500, weight: 0.20f));
            }

            float totalWeight = levels.Sum(l => l.Weight);
            float random = (float)(new Random().NextDouble() * totalWeight);
            float cumulative = 0;

            foreach (var level in levels)
            {
                cumulative += level.Weight;
                if (random <= cumulative)
                    return level;
            }

            return levels.Last();
        }

        private async Task ShowCustomTrainingDialog()
        {
            var dialog = new Window
            {
                Title = "Custom Training Time",
                Width = 400,
                Height = 250,
                WindowStartupLocation = WindowStartupLocation.CenterOwner,
                CanResize = false,
                Background = new SolidColorBrush(Color.FromRgb(40, 40, 45))
            };

            var stack = new StackPanel
            {
                Margin = new Thickness(20),
                Spacing = 15
            };

            var titleText = new TextBlock
            {
                Text = "Set Training Duration",
                FontSize = 18,
                FontWeight = FontWeight.Bold,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230))
            };
            stack.Children.Add(titleText);

            var hoursPanel = new StackPanel { Orientation = Avalonia.Layout.Orientation.Horizontal, Spacing = 10 };
            hoursPanel.Children.Add(new TextBlock
            {
                Text = "Hours:",
                VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center,
                Foreground = new SolidColorBrush(Color.FromRgb(200, 200, 210))
            });
            var hoursInput = new NumericUpDown
            {
                Minimum = 0,
                Maximum = 24,
                Value = 4,
                Width = 100,
                Increment = 1
            };
            hoursPanel.Children.Add(hoursInput);
            stack.Children.Add(hoursPanel);

            var minutesPanel = new StackPanel { Orientation = Avalonia.Layout.Orientation.Horizontal, Spacing = 10 };
            minutesPanel.Children.Add(new TextBlock
            {
                Text = "Minutes:",
                VerticalAlignment = Avalonia.Layout.VerticalAlignment.Center,
                Foreground = new SolidColorBrush(Color.FromRgb(200, 200, 210))
            });
            var minutesInput = new NumericUpDown
            {
                Minimum = 0,
                Maximum = 59,
                Value = 0,
                Width = 100,
                Increment = 15
            };
            minutesPanel.Children.Add(minutesInput);
            stack.Children.Add(minutesPanel);

            var buttonPanel = new StackPanel
            {
                Orientation = Avalonia.Layout.Orientation.Horizontal,
                Spacing = 10,
                HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center,
                Margin = new Thickness(0, 20, 0, 0)
            };

            var startButton = new Button
            {
                Content = "Start Training",
                Width = 150,
                Background = new SolidColorBrush(Color.FromRgb(100, 150, 100)),
                Foreground = Brushes.White
            };
            startButton.Click += async (s, e) =>
            {
                int hours = (int)hoursInput.Value;
                int minutes = (int)minutesInput.Value;
                var duration = TimeSpan.FromHours(hours) + TimeSpan.FromMinutes(minutes);

                if (duration.TotalMinutes < 1)
                {
                    await ShowMessageDialog("Please set at least 1 minute of training time.");
                    return;
                }

                dialog.Close();
                await TrainAIForTime(duration);
            };
            buttonPanel.Children.Add(startButton);

            var cancelButton = new Button
            {
                Content = "Cancel",
                Width = 150,
                Background = new SolidColorBrush(Color.FromRgb(150, 100, 100)),
                Foreground = Brushes.White
            };
            cancelButton.Click += (s, e) => dialog.Close();
            buttonPanel.Children.Add(cancelButton);

            stack.Children.Add(buttonPanel);
            dialog.Content = stack;

            await dialog.ShowDialog(this);
        }

        private async Task ShowMessageDialog(string message)
        {
            var dialog = new Window
            {
                Title = "Notice",
                Width = 300,
                Height = 150,
                WindowStartupLocation = WindowStartupLocation.CenterOwner,
                CanResize = false,
                Background = new SolidColorBrush(Color.FromRgb(40, 40, 45))
            };

            var stack = new StackPanel
            {
                Margin = new Thickness(20),
                Spacing = 15
            };

            stack.Children.Add(new TextBlock
            {
                Text = message,
                TextWrapping = TextWrapping.Wrap,
                Foreground = new SolidColorBrush(Color.FromRgb(220, 220, 230))
            });

            var okButton = new Button
            {
                Content = "OK",
                Width = 100,
                HorizontalAlignment = Avalonia.Layout.HorizontalAlignment.Center,
                Background = new SolidColorBrush(Color.FromRgb(100, 150, 100)),
                Foreground = Brushes.White
            };
            okButton.Click += (s, e) => dialog.Close();
            stack.Children.Add(okButton);

            dialog.Content = stack;
            await dialog.ShowDialog(this);
        }

        private async Task TrainAIForTime(TimeSpan duration)
        {
            try
            {
                trainingCts = new CancellationTokenSource();
                trainingStopwatch = System.Diagnostics.Stopwatch.StartNew();

                statusText.Text = $"Training AI for {duration.TotalHours:F1} hours with progressive difficulty...";
                trainButton.IsEnabled = false;
                newGameButton.IsEnabled = false;

                int totalGames = 0;
                int phase1Games = 0;
                int phase2Games = 0;
                int phase3Games = 0;

                await Task.Run(() =>
                {
                    if (engine == null)
                    {
                        engine = new StockfishEngine("stockfish");
                    }

                    while (trainingStopwatch.Elapsed < duration && !trainingCts.Token.IsCancellationRequested)
                    {
                        int phase = DetermineTrainingPhase(trainingStopwatch.Elapsed, duration);

                        var trainingBoard = new ChessBoard();
                        var level = SelectTrainingLevel(phase);

                        engine.SetSkillLevel(level.Skill);

                        HybridChessAI.GameOutcome outcome;
                        if (totalGames % 2 == 0)
                        {
                            outcome = PlayStockfishVsStockfish(trainingBoard, 150, level);
                        }
                        else
                        {
                            outcome = PlayTensorVsStockfish(trainingBoard, 150, level);
                        }

                        ai.LearnFromGame(trainingBoard.moveHistory, outcome, weAreWhite: true);

                        totalGames++;
                        if (phase == 1) phase1Games++;
                        else if (phase == 2) phase2Games++;
                        else phase3Games++;

                        // OPTIMIZED: Update UI only every 5 games to reduce overhead
                        if (totalGames % 5 == 0)
                        {
                            var elapsed = trainingStopwatch.Elapsed;
                            var remaining = duration - elapsed;
                            string mode = (totalGames % 2 == 0) ? "SF vs SF" : "AI vs SF";
                            int gamesPerMinute = (int)((double)totalGames / elapsed.TotalMinutes);

                            Dispatcher.UIThread.Post(() =>
                            {
                                statusText.Text = $"🚀 FAST TRAINING | Phase {phase}/3 | Games: {totalGames} ({gamesPerMinute}/min)\n" +
                                                $"Elapsed: {elapsed:hh\\:mm\\:ss} | Remaining: {remaining:hh\\:mm\\:ss}\n" +
                                                $"P1: {phase1Games} | P2: {phase2Games} | P3: {phase3Games}";
                            });
                        }

                        if (totalGames % 10 == 0)
                        {
                            try
                            {
                                ai.SaveModel(MODEL_FILE_PATH);
                                Console.WriteLine($"Auto-saved model after {totalGames} games");
                            }
                            catch (Exception ex)
                            {
                                Console.WriteLine($"Auto-save failed: {ex.Message}");
                            }
                        }
                    }

                    trainingStopwatch.Stop();

                    try
                    {
                        ai.SaveModel(MODEL_FILE_PATH);
                        Dispatcher.UIThread.Post(() =>
                        {
                            var finalTime = trainingStopwatch.Elapsed;
                            statusText.Text = $"✅ Training complete! {totalGames} games in {finalTime:hh\\:mm\\:ss}\n" +
                                            $"Phase 1: {phase1Games} | Phase 2: {phase2Games} | Phase 3: {phase3Games}\n" +
                                            $"Model saved to {MODEL_FILE_PATH}";
                        });
                    }
                    catch (Exception ex)
                    {
                        Dispatcher.UIThread.Post(() =>
                        {
                            statusText.Text = $"✅ Training complete! {totalGames} games (Warning: Failed to save model: {ex.Message})";
                        });
                    }
                }, trainingCts.Token);

                statsText.Text = ai.GetStatistics();
            }
            catch (OperationCanceledException)
            {
                var elapsed = trainingStopwatch?.Elapsed ?? TimeSpan.Zero;
                statusText.Text = $"⏹ Training stopped after {elapsed:hh\\:mm\\:ss}. Saving model...";

                try
                {
                    ai.SaveModel(MODEL_FILE_PATH);
                    statusText.Text = $"⏹ Training stopped after {elapsed:hh\\:mm\\:ss}. Model saved.";
                }
                catch (Exception ex)
                {
                    statusText.Text = $"⏹ Training stopped. Failed to save: {ex.Message}";
                }

                statsText.Text = ai.GetStatistics();
            }
            catch (Exception ex)
            {
                statusText.Text = $"Training error: {ex.Message}";
            }
            finally
            {
                trainingStopwatch?.Stop();
                trainingCts?.Dispose();
                trainingCts = null;

                Dispatcher.UIThread.Post(() =>
                {
                    trainButton.IsEnabled = true;
                    newGameButton.IsEnabled = true;
                });
            }
        }

        private int DetermineTrainingPhase(TimeSpan elapsed, TimeSpan total)
        {
            double progress = elapsed.TotalSeconds / total.TotalSeconds;

            if (progress < 0.25)
                return 1;
            else if (progress < 0.65)
                return 2;
            else
                return 3;
        }

        private void CancelTraining()
        {
            if (trainingCts != null && !trainingCts.IsCancellationRequested)
            {
                statusText.Text = "Stopping training and saving model...";
                trainingCts.Cancel();
            }
        }

        private async Task TrainAI()
        {
            try
            {
                trainingCts = new CancellationTokenSource();

                statusText.Text = "Training AI with progressive difficulty... This will take several minutes.";
                trainButton.IsEnabled = false;
                newGameButton.IsEnabled = false;

                await Task.Run(() =>
                {
                    if (engine == null)
                    {
                        engine = new StockfishEngine("stockfish");
                    }

                    const int PHASE1_GAMES = 50;
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"Phase 1: Building confidence against weaker opponents...";
                    });

                    for (int i = 0; i < PHASE1_GAMES && !trainingCts.Token.IsCancellationRequested; i++)
                    {
                        var trainingBoard = new ChessBoard();
                        var level = SelectTrainingLevel(1);

                        engine.SetSkillLevel(level.Skill);

                        HybridChessAI.GameOutcome outcome;
                        if (i % 2 == 0)
                        {
                            outcome = PlayStockfishVsStockfish(trainingBoard, 150, level);
                        }
                        else
                        {
                            outcome = PlayTensorVsStockfish(trainingBoard, 150, level);
                        }

                        ai.LearnFromGame(trainingBoard.moveHistory, outcome, weAreWhite: true);

                        int done = i + 1;
                        // OPTIMIZED: Update UI every 3 games instead of every game
                        if (done % 3 == 0 || done == PHASE1_GAMES)
                        {
                            string mode = (i % 2 == 0) ? "SF vs SF" : "AI vs SF";
                            Dispatcher.UIThread.Post(() =>
                            {
                                statusText.Text = $"🚀 Phase 1/3: {done}/{PHASE1_GAMES} games ({mode})";
                            });
                        }
                    }

                    if (trainingCts.Token.IsCancellationRequested) return;

                    const int PHASE2_GAMES = 75;
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"Phase 2: Mixed difficulty training...";
                    });

                    for (int i = 0; i < PHASE2_GAMES && !trainingCts.Token.IsCancellationRequested; i++)
                    {
                        var trainingBoard = new ChessBoard();
                        var level = SelectTrainingLevel(2);

                        engine.SetSkillLevel(level.Skill);

                        HybridChessAI.GameOutcome outcome;
                        if (i % 2 == 0)
                        {
                            outcome = PlayStockfishVsStockfish(trainingBoard, 150, level);
                        }
                        else
                        {
                            outcome = PlayTensorVsStockfish(trainingBoard, 150, level);
                        }

                        ai.LearnFromGame(trainingBoard.moveHistory, outcome, weAreWhite: true);

                        int done = i + 1;
                        // OPTIMIZED: Update UI every 3 games instead of every game
                        if (done % 3 == 0 || done == PHASE2_GAMES)
                        {
                            string mode = (i % 2 == 0) ? "SF vs SF" : "AI vs SF";
                            Dispatcher.UIThread.Post(() =>
                            {
                                statusText.Text = $"🚀 Phase 2/3: {done}/{PHASE2_GAMES} games ({mode})";
                            });
                        }
                    }

                    if (trainingCts.Token.IsCancellationRequested) return;

                    const int PHASE3_GAMES = 75;
                    Dispatcher.UIThread.Post(() =>
                    {
                        statusText.Text = $"Phase 3: Advanced training against stronger opponents...";
                    });

                    for (int i = 0; i < PHASE3_GAMES && !trainingCts.Token.IsCancellationRequested; i++)
                    {
                        var trainingBoard = new ChessBoard();
                        var level = SelectTrainingLevel(3);

                        engine.SetSkillLevel(level.Skill);

                        HybridChessAI.GameOutcome outcome;
                        if (i % 2 == 0)
                        {
                            outcome = PlayStockfishVsStockfish(trainingBoard, 150, level);
                        }
                        else
                        {
                            outcome = PlayTensorVsStockfish(trainingBoard, 150, level);
                        }

                        ai.LearnFromGame(trainingBoard.moveHistory, outcome, weAreWhite: true);

                        int done = i + 1;
                        // OPTIMIZED: Update UI every 3 games instead of every game
                        if (done % 3 == 0 || done == PHASE3_GAMES)
                        {
                            string mode = (i % 2 == 0) ? "SF vs SF" : "AI vs SF";
                            Dispatcher.UIThread.Post(() =>
                            {
                                statusText.Text = $"🚀 Phase 3/3: {done}/{PHASE3_GAMES} games ({mode})";
                            });
                        }
                    }

                    try
                    {
                        ai.SaveModel(MODEL_FILE_PATH);
                        Dispatcher.UIThread.Post(() =>
                        {
                            statusText.Text = $"✅ Training complete! Model saved. Total: 200 games across all difficulty levels.";
                        });
                    }
                    catch (Exception ex)
                    {
                        Dispatcher.UIThread.Post(() =>
                        {
                            statusText.Text = $"✅ Training complete! (Warning: Failed to save model: {ex.Message})";
                        });
                    }
                }, trainingCts.Token);

                statsText.Text = ai.GetStatistics();
            }
            catch (OperationCanceledException)
            {
                statusText.Text = "⏹ Training stopped. Saving model...";
                try
                {
                    ai.SaveModel(MODEL_FILE_PATH);
                    statusText.Text = "⏹ Training stopped. Model saved.";
                }
                catch (Exception ex)
                {
                    statusText.Text = $"⏹ Training stopped. Failed to save: {ex.Message}";
                }
                statsText.Text = ai.GetStatistics();
            }
            catch (Exception ex)
            {
                statusText.Text = $"Training error: {ex.Message}";
            }
            finally
            {
                trainingCts?.Dispose();
                trainingCts = null;

                Dispatcher.UIThread.Post(() =>
                {
                    trainButton.IsEnabled = true;
                    newGameButton.IsEnabled = true;
                });
            }
        }

        private HybridChessAI.GameOutcome PlayStockfishVsStockfish(ChessBoard trainingBoard, int maxMoves, TrainingLevel level)
        {
            if (engine == null) return HybridChessAI.GameOutcome.Draw;

            for (int i = 0; i < maxMoves; i++)
            {
                var legalMoves = engine.GetLegalMoves(trainingBoard);

                // Check for game over (no legal moves)
                if (legalMoves.Count == 0)
                {
                    // Whoever's turn it is has no moves and loses
                    return trainingBoard.WhiteToMove 
                        ? HybridChessAI.GameOutcome.BlackWin 
                        : HybridChessAI.GameOutcome.WhiteWin;
                }

                string move = engine.GetBestMove(trainingBoard, level.Depth, level.TimeMs);

                if (!string.IsNullOrEmpty(move) && move != "(none)")
                {
                    trainingBoard.MakeMove(move);
                }
                else
                {
                    // Engine returned no move - opponent wins
                    return trainingBoard.WhiteToMove 
                        ? HybridChessAI.GameOutcome.BlackWin 
                        : HybridChessAI.GameOutcome.WhiteWin;
                }
            }

            // Max moves reached = draw
            return HybridChessAI.GameOutcome.Draw;
        }

        private HybridChessAI.GameOutcome PlayTensorVsStockfish(ChessBoard trainingBoard, int maxMoves, TrainingLevel level)
        {
            if (engine == null) return HybridChessAI.GameOutcome.Draw;

            // AI is WHITE, Stockfish is BLACK in this training mode
            for (int i = 0; i < maxMoves; i++)
            {
                var legalMoves = engine.GetLegalMoves(trainingBoard);

                // Check for game over (no legal moves)
                if (legalMoves.Count == 0)
                {
                    // Whoever's turn it is has no moves and loses
                    return trainingBoard.WhiteToMove 
                        ? HybridChessAI.GameOutcome.BlackWin  // AI (white) lost
                        : HybridChessAI.GameOutcome.WhiteWin; // AI (white) won
                }

                string move;

                if (trainingBoard.WhiteToMove)
                {
                    // AI's turn (white)
                    move = ai.SelectMoveForTraining(trainingBoard, legalMoves, depth: 3);

                    if (string.IsNullOrEmpty(move))
                        move = legalMoves[new Random().Next(legalMoves.Count)];
                }
                else
                {
                    // Stockfish's turn (black)
                    move = engine.GetBestMove(trainingBoard, level.Depth, level.TimeMs);
                }

                if (!string.IsNullOrEmpty(move) && move != "(none)")
                {
                    trainingBoard.MakeMove(move);
                }
                else
                {
                    // Move returned null - whoever's turn it is loses
                    return trainingBoard.WhiteToMove 
                        ? HybridChessAI.GameOutcome.BlackWin 
                        : HybridChessAI.GameOutcome.WhiteWin;
                }
            }

            // Max moves reached = draw
            return HybridChessAI.GameOutcome.Draw;
        }

        private async Task StartCompetitionMatch()
        {
            CancelMatch();
            matchCts = new CancellationTokenSource();
            var ct = matchCts.Token;

            await Dispatcher.UIThread.InvokeAsync(() =>
            {
                newGameButton.IsEnabled = false;
                trainButton.IsEnabled = false;
            });

            try
            {
                if (engine == null)
                    engine = new StockfishEngine("stockfish");

                engine.SetSkillLevel(20);

                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    board.Reset();
                    DrawBoard();
                    statusText.Text = "🏁 Match started: RepliKate (White) vs Stockfish MAX (Black)";
                });

                const int MAX_MOVES = 300;
                int moveCount = 0;
                string winner = "Draw";

                await Task.Run(async () =>
                {
                    while (!ct.IsCancellationRequested && moveCount < MAX_MOVES)
                    {
                        var legalMoves = engine.GetLegalMoves(board);

                        // Check for checkmate/stalemate (no legal moves)
                        if (legalMoves.Count == 0)
                        {
                            // Whoever's turn it is has no legal moves and loses
                            winner = board.WhiteToMove ? "Stockfish (Black)" : "RepliKate (White)";
                            await Dispatcher.UIThread.InvokeAsync(() =>
                            {
                                statusText.Text = $"🏆 GAME OVER! Winner: {winner} (checkmate/stalemate)";
                            });
                            break;
                        }

                        string move;
                        if (board.WhiteToMove)
                        {
                            // RepliKate's turn (White)
                            move = ai.SelectMove(board, legalMoves, depth: 20);
                            if (string.IsNullOrEmpty(move))
                            {
                                // RepliKate has no move - loses
                                winner = "Stockfish (Black)";
                                await Dispatcher.UIThread.InvokeAsync(() =>
                                {
                                    statusText.Text = $"🏆 GAME OVER! Winner: {winner} (RepliKate failed to move)";
                                });
                                break;
                            }

                            await Dispatcher.UIThread.InvokeAsync(() =>
                            {
                                statusText.Text = $"Move {moveCount + 1}: White (RepliKate) → {move}";
                            });
                        }
                        else
                        {
                            // Stockfish's turn (Black)
                            move = engine.GetBestMove(board, 25);
                            if (string.IsNullOrEmpty(move) || move == "(none)")
                            {
                                // Stockfish has no move - Stockfish loses
                                winner = "RepliKate (White)";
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

                        // OPTIMIZED: Update board every 2 moves instead of every move for speed
                        if (moveCount % 2 == 0)
                        {
                            await Dispatcher.UIThread.InvokeAsync(() =>
                            {
                                DrawBoard();
                                statsText.Text = ai.GetStatistics();
                            });
                        }

                        // No delay - run at maximum speed!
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
                }, ct);

                // Learn from the completed game
                if (!ct.IsCancellationRequested && board.moveHistory.Count > 0)
                {
                    await Task.Run(() =>
                    {
                        // Determine proper outcome (AI is white in competition matches)
                        HybridChessAI.GameOutcome outcome = DetermineGameOutcome(board, aiIsWhite: true);

                        // Override with explicit winner if detected during play
                        if (winner.Contains("RepliKate"))
                            outcome = HybridChessAI.GameOutcome.WhiteWin;
                        else if (winner.Contains("Stockfish"))
                            outcome = HybridChessAI.GameOutcome.BlackWin;
                        else if (winner == "Draw")
                            outcome = HybridChessAI.GameOutcome.Draw;

                        // Learn from the game (AI was white)
                        ai.LearnFromGame(board.moveHistory, outcome, weAreWhite: true);

                        Dispatcher.UIThread.Post(() =>
                        {
                            Console.WriteLine($"Learned from competition game: Outcome = {outcome}");
                        });
                    }, ct);
                }

                bool shouldLoopPlay = false;
                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    shouldLoopPlay = loopPlayToggle?.IsChecked == true;
                });

                if (!ct.IsCancellationRequested && shouldLoopPlay)
                {
                    await Dispatcher.UIThread.InvokeAsync(() =>
                    {
                        statusText.Text = "♻️ Loop Play enabled - Starting new game in 2 seconds...";
                    });

                    await Task.Delay(2000, ct);

                    await Dispatcher.UIThread.InvokeAsync(async () =>
                    {
                        await StartCompetitionMatch();
                    });
                }
                else
                {
                    await Dispatcher.UIThread.InvokeAsync(() =>
                    {
                        newGameButton.IsEnabled = true;
                        trainButton.IsEnabled = true;
                    });
                }
            }
            catch (OperationCanceledException)
            {
                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    statusText.Text = "⏹ Match cancelled.";
                    newGameButton.IsEnabled = true;
                    trainButton.IsEnabled = true;
                });
            }
            catch (Exception ex)
            {
                await Dispatcher.UIThread.InvokeAsync(() =>
                {
                    statusText.Text = $"Error: {ex.Message}";
                    newGameButton.IsEnabled = true;
                    trainButton.IsEnabled = true;
                });
            }
            finally
            {
                matchCts = null;
            }
        }

        private void CancelMatch()
        {
            if (matchCts != null && !matchCts.IsCancellationRequested)
            {
                matchCts.Cancel();

                Dispatcher.UIThread.Post(() =>
                {
                    newGameButton.IsEnabled = true;
                    trainButton.IsEnabled = true;
                });
            }
        }

        private void ResetBoard()
        {
            CancelMatch();
            board.Reset();
            selectedSquare = null;
            DrawBoard();
            statusText.Text = "Board reset. Train AI and start a new match!";
        }

        /// <summary>
        /// Determine game outcome from current board state
        /// </summary>
        private HybridChessAI.GameOutcome DetermineGameOutcome(ChessBoard gameBoard, bool aiIsWhite)
        {
            if (engine == null) return HybridChessAI.GameOutcome.Unknown;

            var legalMoves = engine.GetLegalMoves(gameBoard);

            // No legal moves = checkmate or stalemate
            if (legalMoves.Count == 0)
            {
                // Check if in check (checkmate) or not (stalemate)
                // If it's white's turn and no moves, white lost (black won)
                // If it's black's turn and no moves, black lost (white won)
                if (gameBoard.WhiteToMove)
                {
                    // White has no moves
                    return HybridChessAI.GameOutcome.BlackWin;
                }
                else
                {
                    // Black has no moves
                    return HybridChessAI.GameOutcome.WhiteWin;
                }
            }

            // Game is still ongoing or ended by max moves (draw)
            return HybridChessAI.GameOutcome.Draw;
        }
    }

    public class StockfishEngine
    {
        private Process process;
        private int currentSkillLevel = 20;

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

        public void SetSkillLevel(int skillLevel)
        {
            skillLevel = Math.Max(0, Math.Min(20, skillLevel));
            currentSkillLevel = skillLevel;

            SendCommand($"setoption name Skill Level value {skillLevel}");

            if (skillLevel < 20)
            {
                int elo = 1350 + (skillLevel * 100);
                SendCommand($"setoption name UCI_LimitStrength value true");
                SendCommand($"setoption name UCI_Elo value {elo}");
            }
            else
            {
                SendCommand($"setoption name UCI_LimitStrength value false");
            }

            SendCommand("isready");
            WaitForResponse("readyok");
        }

        public string GetBestMove(ChessBoard board, int depth = 10, int? timeMs = null)
        {
            string positionCmd = "position startpos";
            if (board.moveHistory.Count > 0)
                positionCmd += " moves " + string.Join(" ", board.moveHistory);

            SendCommand(positionCmd);

            if (timeMs.HasValue)
            {
                SendCommand($"go movetime {timeMs.Value}");
            }
            else
            {
                SendCommand($"go depth {depth}");
            }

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

        public void Dispose()
        {
            try
            {
                SendCommand("quit");
                process?.WaitForExit(1000);
                process?.Kill();
                process?.Dispose();
            }
            catch { }
        }
    }
}