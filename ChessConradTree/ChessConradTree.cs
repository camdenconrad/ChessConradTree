using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using RepliKate;

namespace ChessConradTree
{
    // Simple chess board representation
    public class ChessBoard
    {
        private string[,] board;
        public List<string> moveHistory;
        
        public ChessBoard()
        {
            board = new string[8, 8];
            moveHistory = new List<string>();
            InitializeBoard();
        }
        
        private void InitializeBoard()
        {
            // Empty squares
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    board[i, j] = "";
            
            // White pieces (row 0 and 1)
            string[] backRank = { "R", "N", "B", "Q", "K", "B", "N", "R" };
            for (int i = 0; i < 8; i++)
            {
                board[0, i] = backRank[i];
                board[1, i] = "P";
            }
            
            // Black pieces (row 6 and 7)
            for (int i = 0; i < 8; i++)
            {
                board[7, i] = backRank[i].ToLower();
                board[6, i] = "p";
            }
        }
        
        public void MakeMove(string move)
        {
            // Parse UCI move format (e.g., "e2e4")
            if (move.Length < 4) return;
            
            int fromFile = move[0] - 'a';
            int fromRank = move[1] - '1';
            int toFile = move[2] - 'a';
            int toRank = move[3] - '1';
            
            // Move the piece
            board[toRank, toFile] = board[fromRank, fromFile];
            board[fromRank, fromFile] = "";
            
            // Handle promotion
            if (move.Length == 5)
            {
                char promotion = move[4];
                board[toRank, toFile] = char.IsUpper(board[toRank, toFile][0]) 
                    ? promotion.ToString().ToUpper() 
                    : promotion.ToString().ToLower();
            }
            
            moveHistory.Add(move);
        }
        
        public string GetFEN()
        {
            // Simplified FEN generation (just piece positions)
            string fen = "";
            
            for (int rank = 7; rank >= 0; rank--)
            {
                int emptyCount = 0;
                for (int file = 0; file < 8; file++)
                {
                    if (board[rank, file] == "")
                    {
                        emptyCount++;
                    }
                    else
                    {
                        if (emptyCount > 0)
                        {
                            fen += emptyCount.ToString();
                            emptyCount = 0;
                        }
                        fen += board[rank, file];
                    }
                }
                if (emptyCount > 0)
                    fen += emptyCount.ToString();
                
                if (rank > 0)
                    fen += "/";
            }
            
            // Add basic game state (white to move, no castling info for simplicity)
            fen += " w KQkq - 0 1";
            return fen;
        }
        
        public void PrintBoard()
        {
            Console.WriteLine("\n  a b c d e f g h");
            Console.WriteLine("  ---------------");
            for (int rank = 7; rank >= 0; rank--)
            {
                Console.Write($"{rank + 1}|");
                for (int file = 0; file < 8; file++)
                {
                    string piece = board[rank, file];
                    Console.Write(piece == "" ? ". " : piece + " ");
                }
                Console.WriteLine($"|{rank + 1}");
            }
            Console.WriteLine("  ---------------");
            Console.WriteLine("  a b c d e f g h\n");
        }

    }
    
    // Encoder to convert chess moves to tensors
    public class ChessMoveEncoder
    {
        private const int TENSOR_SIZE = 64; // 8x8 board representation
        
        public static Tensor EncodeBoardState(ChessBoard board)
        {
            // Create a tensor representing the current board state
            Tensor tensor = new Tensor(TENSOR_SIZE);
            string fen = board.GetFEN();
            
            // Simple encoding: position + piece type
            int index = 0;
            foreach (char c in fen.Split(' ')[0])
            {
                if (char.IsDigit(c))
                {
                    index += (c - '0');
                }
                else if (c != '/')
                {
                    if (index < TENSOR_SIZE)
                    {
                        tensor.Data[index] = EncodeChessPiece(c);
                        index++;
                    }
                }
            }
            
            return tensor;
        }
        
        public static Tensor EncodeMove(string move)
        {
            // Encode a move as a tensor
            Tensor tensor = new Tensor(TENSOR_SIZE);
            
            if (move.Length >= 4)
            {
                // From square
                int fromFile = move[0] - 'a';
                int fromRank = move[1] - '1';
                int fromIndex = fromRank * 8 + fromFile;
                
                // To square
                int toFile = move[2] - 'a';
                int toRank = move[3] - '1';
                int toIndex = toRank * 8 + toFile;
                
                // Mark from and to squares
                if (fromIndex < TENSOR_SIZE)
                    tensor.Data[fromIndex] = 1.0f;
                if (toIndex < TENSOR_SIZE)
                    tensor.Data[toIndex] = -1.0f;
                
                // Encode move vector
                tensor.Data[fromIndex] = (toFile - fromFile) / 7.0f;
                tensor.Data[toIndex] = (toRank - fromRank) / 7.0f;
            }
            
            return tensor;
        }
        
        public static Tensor EncodeMoveSequence(List<string> moves)
        {
            // Encode the entire move sequence into a single tensor
            Tensor tensor = new Tensor(TENSOR_SIZE);
            
            for (int i = 0; i < Math.Min(moves.Count, 32); i++)
            {
                string move = moves[moves.Count - 1 - i]; // Most recent first
                if (move.Length >= 4)
                {
                    int fromFile = move[0] - 'a';
                    int fromRank = move[1] - '1';
                    int toFile = move[2] - 'a';
                    int toRank = move[3] - '1';
                    
                    int fromIndex = fromRank * 8 + fromFile;
                    int toIndex = toRank * 8 + toFile;
                    
                    float decay = (float)Math.Exp(-i * 0.1); // Recent moves weighted higher
                    
                    if (fromIndex < TENSOR_SIZE)
                        tensor.Data[fromIndex] += decay * 0.5f;
                    if (toIndex < TENSOR_SIZE)
                        tensor.Data[toIndex] += decay * 1.0f;
                }
            }
            
            return tensor;
        }
        
        private static float EncodeChessPiece(char piece)
        {
            return piece switch
            {
                'P' => 1.0f,
                'N' => 3.0f,
                'B' => 3.5f,
                'R' => 5.0f,
                'Q' => 9.0f,
                'K' => 100.0f,
                'p' => -1.0f,
                'n' => -3.0f,
                'b' => -3.5f,
                'r' => -5.0f,
                'q' => -9.0f,
                'k' => -100.0f,
                _ => 0.0f
            };
        }
        
        public static string DecodeMoveFromTensor(Tensor tensor, ChessBoard board, List<string> legalMoves)
        {
            // Find the best matching legal move based on the tensor prediction
            if (legalMoves.Count == 0)
                return null;
            
            float bestScore = float.MinValue;
            string bestMove = legalMoves[0];
            
            foreach (string move in legalMoves)
            {
                Tensor moveTensor = EncodeMove(move);
                float score = CosineSimilarity(tensor, moveTensor);
                
                if (score > bestScore)
                {
                    bestScore = score;
                    bestMove = move;
                }
            }
            
            return bestMove;
        }
        
        private static float CosineSimilarity(Tensor a, Tensor b)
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
    }
    
    // Stockfish UCI interface
    public class StockfishEngine
    {
        private Process process;
        private bool isReady;
        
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
            isReady = true;
        }
        
        public string GetBestMove(ChessBoard board, int depth = 10)
        {
            if (!isReady) return null;
            
            // Send position
            string positionCmd = "position startpos";
            if (board.moveHistory.Count > 0)
            {
                positionCmd += " moves " + string.Join(" ", board.moveHistory);
            }
            SendCommand(positionCmd);
            
            // Request best move
            SendCommand($"go depth {depth}");
            
            string response = "";
            while (!response.StartsWith("bestmove"))
            {
                response = process.StandardOutput.ReadLine();
                if (response == null) break;
            }
            
            if (response != null && response.StartsWith("bestmove"))
            {
                string[] parts = response.Split(' ');
                if (parts.Length > 1)
                    return parts[1];
            }
            
            return null;
        }
        
        public List<string> GetLegalMoves(ChessBoard board)
        {
            // Get legal moves by asking stockfish to analyze position
            string positionCmd = "position startpos";
            if (board.moveHistory.Count > 0)
            {
                positionCmd += " moves " + string.Join(" ", board.moveHistory);
            }
            SendCommand(positionCmd);
            SendCommand("go perft 1");
            
            List<string> moves = new List<string>();
            string line;
            while ((line = process.StandardOutput.ReadLine()) != null)
            {
                if (line.StartsWith("Nodes searched:") || line.Contains("Nodes searched"))
                    break;
                    
                string[] parts = line.Split(':');
                if (parts.Length > 0)
                {
                    string move = parts[0].Trim();
                    if (move.Length >= 4 && move.Length <= 5)
                        moves.Add(move);
                }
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
            string line;
            while ((line = process.StandardOutput.ReadLine()) != null)
            {
                if (line.Contains(expected))
                    break;
            }
        }
        
        public void Close()
        {
            SendCommand("quit");
            process.WaitForExit(1000);
            process.Close();
        }
    }
    
    // Main chess AI using ConradTree
    public class ConradChessAI
    {
        private TensorSequenceTree brain;
        private List<Tensor> gameSequence;
        private Random random;
        
        public ConradChessAI(int contextWindow = 120)
        {
            brain = new TensorSequenceTree(contextWindow, 0.95f);
            gameSequence = new List<Tensor>();
            random = new Random();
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
                Console.WriteLine(brain.GetStatistics());
            }
        }
        
        public string SelectMove(ChessBoard board, List<string> legalMoves, bool useConradTree = true)
        {
            if (legalMoves.Count == 0)
                return null;
            
            if (!useConradTree || brain.GetTensorSize() == 0)
            {
                // Random move
                return legalMoves[random.Next(legalMoves.Count)];
            }
            
            // Use ConradTree to predict next move
            Tensor[] context = board.moveHistory
                .TakeLast(brain.GetMaxContextWindow() - 1)
                .Select(m => ChessMoveEncoder.EncodeMove(m))
                .ToArray();
            
            if (context.Length == 0)
            {
                return legalMoves[random.Next(legalMoves.Count)];
            }
            
            var predictions = brain.GetTopPredictions(context, 5);
            
            if (predictions.Count > 0)
            {
                // Try to match predictions with legal moves
                foreach (var (tensor, confidence) in predictions)
                {
                    string move = ChessMoveEncoder.DecodeMoveFromTensor(tensor, board, legalMoves);
                    if (legalMoves.Contains(move))
                    {
                        Console.WriteLine($"ConradTree selected: {move} (confidence: {confidence:F3})");
                        return move;
                    }
                }
            }
            
            // Fallback to random
            Console.WriteLine("Fallback to random move");
            return legalMoves[random.Next(legalMoves.Count)];
        }
        
        public void SaveBrain(string filename)
        {
            Console.WriteLine($"Brain statistics:\n{brain.GetStatistics()}");
        }
    }
    
    // Main game controller
    public class ChessGame
    {
        private ChessBoard board;
        private StockfishEngine engine;
        private ConradChessAI ai;
        private bool conradPlaysWhite;
        
        public ChessGame(string stockfishPath, bool conradPlaysWhite = true)
        {
            board = new ChessBoard();
            engine = new StockfishEngine(stockfishPath);
            ai = new ConradChessAI();
            this.conradPlaysWhite = conradPlaysWhite;
        }
        
        public void PlayGame(int maxMoves = 100, bool showBoard = true, int stockfishDepth = 10)
        {
            Console.WriteLine($"\n=== Starting New Game ===");
            Console.WriteLine($"Conrad plays: {(conradPlaysWhite ? "White" : "Black")}");
            Console.WriteLine($"Stockfish depth: {stockfishDepth}\n");
            
            bool whiteToMove = true;
            int moveCount = 0;
            
            while (moveCount < maxMoves)
            {
                if (showBoard)
                {
                    board.PrintBoard();
                    Console.WriteLine($"Move {moveCount / 2 + 1}: {(whiteToMove ? "White" : "Black")} to move");
                }
                
                string move;
                bool isConradTurn = (whiteToMove && conradPlaysWhite) || (!whiteToMove && !conradPlaysWhite);
                
                if (isConradTurn)
                {
                    // Conrad's turn - use AI with learning
                    Console.WriteLine("Conrad is thinking...");
                    List<string> legalMoves = GetSimpleLegalMoves();
                    
                    if (legalMoves.Count == 0)
                    {
                        Console.WriteLine("No legal moves - game over!");
                        break;
                    }
                    
                    bool useTree = board.moveHistory.Count > 10; // Start using tree after 10 moves
                    move = ai.SelectMove(board, legalMoves, useTree);
                }
                else
                {
                    // Stockfish's turn
                    Console.WriteLine("Stockfish is thinking...");
                    move = engine.GetBestMove(board, stockfishDepth);
                    
                    if (move == null || move == "(none)")
                    {
                        Console.WriteLine("Stockfish found no move - game over!");
                        break;
                    }
                }
                
                Console.WriteLine($"Move played: {move}\n");
                board.MakeMove(move);
                
                whiteToMove = !whiteToMove;
                moveCount++;
                
                Thread.Sleep(100); // Small delay for readability
            }
            
            Console.WriteLine("\n=== Game Over ===");
            board.PrintBoard();
            
            // Learn from this game
            ai.LearnFromGame(board.moveHistory);
        }
        
        private List<string> GetSimpleLegalMoves()
        {
            // Get legal moves from stockfish
            return engine.GetLegalMoves(board);
        }
        
        public void PlayMultipleGames(int gameCount, int movesPerGame = 60, int stockfishDepth = 8)
        {
            Console.WriteLine($"\n=== Playing {gameCount} Training Games ===\n");
            
            for (int i = 0; i < gameCount; i++)
            {
                Console.WriteLine($"\n>>> Game {i + 1}/{gameCount} <<<");
                
                // Alternate who plays white
                conradPlaysWhite = (i % 2 == 0);
                
                // Create new board for each game
                board = new ChessBoard();
                
                PlayGame(movesPerGame, showBoard: false, stockfishDepth);
                
                Console.WriteLine($"Game {i + 1} completed. Total moves: {board.moveHistory.Count}");
            }
            
            Console.WriteLine("\n=== Training Complete ===");
            ai.SaveBrain("conrad_chess_brain.dat");
        }
        
        public void Close()
        {
            engine.Close();
        }
    }
    
    // Program entry point
    class Program
    {
        // static void Main(string[] args)
        // {
        //     Console.WriteLine("=== Conrad Chess AI ===");
        //     Console.WriteLine("Using TensorSequenceTree for chess move prediction\n");
        //
        //     // Path to stockfish executable
        //     string stockfishPath = "stockfish"; // Change this to your stockfish path
        //     // e.g., "C:\\stockfish\\stockfish-windows-x86-64-avx2.exe"
        //     // or on Linux/Mac: "/usr/local/bin/stockfish"
        //
        //     if (args.Length > 0)
        //     {
        //         stockfishPath = args[0];
        //     }
        //
        //     Console.WriteLine($"Stockfish path: {stockfishPath}");
        //     Console.WriteLine("Make sure Stockfish is installed and the path is correct!\n");
        //
        //     try
        //     {
        //         ChessGame game = new ChessGame(stockfishPath, conradPlaysWhite: true);
        //
        //         // Play multiple training games
        //         game.PlayMultipleGames(gameCount: 5, movesPerGame: 40, stockfishDepth: 5);
        //
        //         // Then play one demonstration game with full display
        //         Console.WriteLine("\n\n=== Final Demonstration Game ===");
        //         game.PlayGame(maxMoves: 80, showBoard: true, stockfishDepth: 10);
        //
        //         game.Close();
        //     }
        //     catch (Exception ex)
        //     {
        //         Console.WriteLine($"Error: {ex.Message}");
        //         Console.WriteLine("\nMake sure:");
        //         Console.WriteLine("1. Stockfish is installed");
        //         Console.WriteLine("2. The path to stockfish is correct");
        //         Console.WriteLine("3. You have the Tensor.cs and TensorSequenceTree.cs files in the same namespace");
        //     }
        //
        //     Console.WriteLine("\nPress any key to exit...");
        //     Console.ReadKey();
        // }
    }
}
