# Conrad Chess AI - GUI Edition

Chess application combining TensorSequenceTree with minimax + beam search and visual GUI!

## Quick Setup

### 1. Install Stockfish

**Option 1 - AUR (if you have yay/paru):**
```bash
yay -S stockfish
```

**Option 2 - Direct Download:**
```bash
wget https://github.com/official-stockfish/Stockfish/releases/download/sf_16.1/stockfish-ubuntu-x86-64-avx2.tar
tar -xvf stockfish-ubuntu-x86-64-avx2.tar
sudo cp stockfish/stockfish-ubuntu-x86-64-avx2 /usr/local/bin/stockfish
sudo chmod +x /usr/local/bin/stockfish
```

### 2. Build and Run

Make sure your Tensor.cs and TensorSequenceTree.cs are in the ChessConradTree namespace:

```csharp
namespace ChessConradTree
{
    public class Tensor { ... }
    public class TensorSequenceTree { ... }
}
```

Then build:
```bash
dotnet restore
dotnet build
dotnet run
```

## Files Needed

Make sure you have ALL these files in your project folder:
- ✅ ChessConradTree.csproj
- ✅ Program.cs
- ✅ App.axaml + App.axaml.cs
- ✅ MainWindow.axaml + MainWindow.axaml.cs
- ✅ ChessBoardModel.cs
- ✅ HybridChessAI.cs
- ⚠️  **Tensor.cs** (your file - must be in ChessConradTree namespace)
- ⚠️  **TensorSequenceTree.cs** (your file - must be in ChessConradTree namespace)

## Important: Namespace Fix

Your Tensor.cs and TensorSequenceTree.cs MUST use the `ChessConradTree` namespace, not `ConradTree`:

Change this:
```csharp
namespace ConradTree  // ❌ OLD
```

To this:
```csharp
namespace ChessConradTree  // ✅ CORRECT
```

## How to Use

1. Click "Train AI (5 games)" to teach it patterns
2. Click "New Game vs AI" to play (you're White)
3. Click piece, then destination square
4. Watch AI respond with tensor-guided moves!

## Troubleshooting

**"Cannot resolve symbol 'Tensor'"**
- Make sure Tensor.cs is in the ChessConradTree namespace
- Rebuild the project

**"Multiple entry points"**
- Delete any old ChessConradTree.cs console program
- Only Program.cs should have Main()

**"Stockfish not found"**
- Run `which stockfish` to verify installation
- Make sure it's in your PATH
