#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "  Agentic RAG Chatbot - Setup & Run"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if Python 3 is available
echo "🔍 Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 is not installed. Please install Python 3.8 or higher.${NC}"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "${GREEN}✅ Found Python $(python3 --version)${NC}"

# Check Python version (need 3.8+)
PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d'.' -f1)
PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d'.' -f2)
if [ "$PYTHON_MAJOR" -lt 3 ] || ([ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -lt 8 ]); then
    echo -e "${RED}❌ Python 3.8 or higher is required. Found: $PYTHON_VERSION${NC}"
    exit 1
fi

# Check if pip is available
echo ""
echo "🔍 Checking pip installation..."
if ! command -v pip3 &> /dev/null; then
    echo -e "${YELLOW}⚠️  pip3 not found. Attempting to install...${NC}"
    python3 -m ensurepip --upgrade || {
        echo -e "${RED}❌ Could not install pip. Please install pip manually.${NC}"
        exit 1
    }
fi
echo -e "${GREEN}✅ Found pip${NC}"

# Check if Ollama is installed and running
echo ""
echo "🔍 Checking Ollama installation..."
if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}⚠️  Ollama is not installed.${NC}"
    echo -e "${YELLOW}   Attempting to install Ollama...${NC}"
    
    # Detect OS and install Ollama
    OS="$(uname -s)"
    case "${OS}" in
        Linux*)
            echo -e "${YELLOW}   Installing Ollama for Linux...${NC}"
            curl -fsSL https://ollama.ai/install.sh | sh || {
                echo -e "${RED}❌ Failed to install Ollama automatically.${NC}"
                echo -e "${YELLOW}   Please install manually from: https://ollama.ai${NC}"
                exit 1
            }
            ;;
        Darwin*)
            echo -e "${YELLOW}   Installing Ollama for macOS...${NC}"
            if command -v brew &> /dev/null; then
                brew install ollama || {
                    echo -e "${RED}❌ Failed to install Ollama via Homebrew.${NC}"
                    echo -e "${YELLOW}   Please install manually from: https://ollama.ai${NC}"
                    exit 1
                }
            else
                echo -e "${YELLOW}   Homebrew not found. Please install Ollama manually:${NC}"
                echo -e "${YELLOW}   1. Download from: https://ollama.ai${NC}"
                echo -e "${YELLOW}   2. Or install Homebrew: /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"${NC}"
                echo -e "${YELLOW}   3. Then run: brew install ollama${NC}"
                exit 1
            fi
            ;;
        *)
            echo -e "${RED}❌ Automatic Ollama installation not supported for this OS.${NC}"
            echo -e "${YELLOW}   Please install Ollama manually from: https://ollama.ai${NC}"
            exit 1
            ;;
    esac
    
    echo -e "${GREEN}✅ Ollama installed successfully${NC}"
    
    # Start Ollama service
    echo -e "${YELLOW}   Starting Ollama service...${NC}"
    ollama serve &
    sleep 3  # Wait for service to start
fi

# Check if Ollama service is running
echo ""
echo "🔍 Checking Ollama service..."
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${YELLOW}⚠️  Ollama service is not running. Starting it...${NC}"
    ollama serve > /dev/null 2>&1 &
    sleep 3
    
    # Check again
    if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo -e "${RED}❌ Ollama service failed to start.${NC}"
        echo -e "${YELLOW}   Please start Ollama manually: ollama serve${NC}"
        exit 1
    fi
fi
echo -e "${GREEN}✅ Ollama is running${NC}"

# Check if required Ollama models are available
echo ""
echo "🔍 Checking Ollama models..."
MISSING_MODELS=0

if ! ollama list 2>/dev/null | grep -q "llama3:8b"; then
    echo -e "${YELLOW}⚠️  Model 'llama3:8b' not found.${NC}"
    echo -e "${YELLOW}   Installing... (this may take a few minutes)${NC}"
    ollama pull llama3:8b || {
        echo -e "${RED}❌ Failed to pull llama3:8b model${NC}"
        MISSING_MODELS=1
    }
fi

if ! ollama list 2>/dev/null | grep -q "nomic-embed-text"; then
    echo -e "${YELLOW}⚠️  Model 'nomic-embed-text' not found.${NC}"
    echo -e "${YELLOW}   Installing... (this may take a few minutes)${NC}"
    ollama pull nomic-embed-text || {
        echo -e "${RED}❌ Failed to pull nomic-embed-text model${NC}"
        MISSING_MODELS=1
    }
fi

if [ $MISSING_MODELS -eq 0 ]; then
    echo -e "${GREEN}✅ Required Ollama models are available${NC}"
fi

# Install Python dependencies
echo ""
echo "📦 Installing Python dependencies..."
if [ -f "requirements.txt" ]; then
    pip3 install --upgrade pip --quiet
    pip3 install -r requirements.txt
    echo -e "${GREEN}✅ Dependencies installed${NC}"
else
    echo -e "${RED}❌ requirements.txt not found!${NC}"
    exit 1
fi

# Create .env file if it doesn't exist
echo ""
echo "🔧 Setting up environment..."
if [ ! -f ".env" ]; then
    if [ -f "env.example" ]; then
        cp env.example .env
        echo -e "${GREEN}✅ Created .env file from env.example${NC}"
        echo -e "${YELLOW}⚠️  Please review .env file and update if needed${NC}"
    else
        echo -e "${YELLOW}⚠️  No .env file found. Creating default...${NC}"
        cat > .env << EOF
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3:8b

# Embedding Configuration
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text

# ChromaDB Configuration
CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION_NAME=documents

# Retrieval Settings
RERANK_TOP_K=4
EOF
        echo -e "${GREEN}✅ Created default .env file${NC}"
    fi
else
    echo -e "${GREEN}✅ .env file exists${NC}"
fi

# Create necessary directories
echo ""
echo "📁 Creating necessary directories..."
mkdir -p artifacts
mkdir -p chroma_db
mkdir -p data
mkdir -p temp_uploads
echo -e "${GREEN}✅ Directories created${NC}"

# Check if Streamlit is installed
echo ""
echo "🔍 Verifying Streamlit installation..."
if ! python3 -c "import streamlit" 2>/dev/null; then
    echo -e "${RED}❌ Streamlit is not installed properly${NC}"
    exit 1
fi
echo -e "${GREEN}✅ Streamlit is installed${NC}"

# Launch Streamlit app
echo ""
echo "=========================================="
echo -e "${GREEN}🚀 Launching Streamlit app...${NC}"
echo "=========================================="
echo ""
echo "The app will open in your default browser."
echo "If it doesn't, navigate to: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server."
echo ""

# Run Streamlit
streamlit run app.py
