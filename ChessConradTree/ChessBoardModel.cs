
using System;
using System.Collections.Generic;
using ChessConradTree;

namespace ChessConradTreeGUI
{
    public class ChessBoard
    {
        private string[,] board;
        public List<string> moveHistory;
        public bool WhiteToMove { get; private set; }

        public ChessBoard()
        {
            board = new string[8, 8];
            moveHistory = new List<string>();
            WhiteToMove = true;
            InitializeBoard();
        }

        private ChessBoard(string[,] boardCopy, List<string> historyCopy, bool whiteToMove)
        {
            board = (string[,])boardCopy.Clone();
            moveHistory = new List<string>(historyCopy);
            WhiteToMove = whiteToMove;
        }
        public ChessBoard Clone()
        {
            return new ChessBoard(board, moveHistory, WhiteToMove);
        }


        private void InitializeBoard()
        {
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 8; j++)
                    board[i, j] = "";

            string[] backRank = { "R", "N", "B", "Q", "K", "B", "N", "R" };
            for (int i = 0; i < 8; i++)
            {
                board[0, i] = backRank[i];
                board[1, i] = "P";
                board[7, i] = backRank[i].ToLower();
                board[6, i] = "p";
            }
        }

        public string GetPieceAt(int rank, int file)
        {
            if (rank < 0 || rank > 7 || file < 0 || file > 7)
                return "";
            return board[rank, file];
        }

        public void MakeMove(string move)
        {
            if (move.Length < 4) return;

            int fromFile = move[0] - 'a';
            int fromRank = move[1] - '1';
            int toFile = move[2] - 'a';
            int toRank = move[3] - '1';

            board[toRank, toFile] = board[fromRank, fromFile];
            board[fromRank, fromFile] = "";

            if (move.Length == 5)
            {
                char promotion = move[4];
                board[toRank, toFile] = char.IsUpper(board[toRank, toFile][0])
                    ? promotion.ToString().ToUpper()
                    : promotion.ToString().ToLower();
            }

            moveHistory.Add(move);
            WhiteToMove = !WhiteToMove;
        }


        public string GetFEN()
        {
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

            fen += $" {(WhiteToMove ? 'w' : 'b')} KQkq - 0 1";
            return fen;
        }

        public void Reset()
        {
            moveHistory.Clear();
            WhiteToMove = true;
            InitializeBoard();
        }
    }

    public class ChessMoveEncoder
    {
        private const int TENSOR_SIZE = 64;

        public static Tensor EncodeMove(string move)
        {
            Tensor tensor = new Tensor(TENSOR_SIZE);

            if (move.Length >= 4)
            {
                int fromFile = move[0] - 'a';
                int fromRank = move[1] - '1';
                int fromIndex = fromRank * 8 + fromFile;

                int toFile = move[2] - 'a';
                int toRank = move[3] - '1';
                int toIndex = toRank * 8 + toFile;

                if (fromIndex < TENSOR_SIZE)
                    tensor.Data[fromIndex] = 1.0f;
                if (toIndex < TENSOR_SIZE)
                    tensor.Data[toIndex] = -1.0f;

                tensor.Data[fromIndex] = (toFile - fromFile) / 7.0f;
                tensor.Data[toIndex] = (toRank - fromRank) / 7.0f;
            }

            return tensor;
        }
    }
}
