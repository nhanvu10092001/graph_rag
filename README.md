# Graph RAG with ARK: Agentic Knowledge-Graph Retrieval, Distilled to a 0.6B Model

[![Docker Compose](https://img.shields.io/badge/Docker-Compose_Ready-blue?logo=docker)](./docker-compose.yml)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)](./BE)
[![React 19](https://img.shields.io/badge/Frontend-React_19-61DAFB?logo=react)](./FE)
[![pgvector](https://img.shields.io/badge/Vector_DB-PostgreSQL_pgvector-336791?logo=postgresql)](https://github.com/pgvector/pgvector)
[![vLLM](https://img.shields.io/badge/Serving-vLLM-blueviolet)](https://github.com/vllm-project/vllm)

This repository holds a Graph RAG research project built on **LLM Utils**, a modular RAG and multi-agent framework. The fuller, production-oriented version of the framework lives in [`chatbot`](https://github.com/nhanvu10092001/chatbot).

## 🔬 Research: Distilling ARK into a Small Language Model

[ARK (Adaptive Retriever of Knowledge)](https://arxiv.org/abs/2601.13969) ([code](https://github.com/mims-harvard/ark)) is an agentic retriever over knowledge graphs. It gives an LLM two tools: **Global Search** (BM25 over node text) and **Neighborhood Exploration** (one-hop expansion). It then fuses several agents' results with Voting Rank Fusion. ARK is by its original authors. Our work in this project:

- **Teacher-to-student distillation.** We mined exploration trajectories from Gemini 3.6 Flash, kept those with Recall@20 > 0 (rejection sampling), and distilled them into **Qwen3-0.6B with QLoRA (INT4 NF4)**.
- **BM25 vs. dense retrieval.** We tested ARK's lexical design choice against dense embeddings (`text-embedding-3-large`) under the same agent setup.
- **Integration.** We added ARK as a first-class retriever in the framework ([`llm_utils_graph_rag/services/ark_*.py`](RAG_package/packages/llm-utils-graph-rag/src/llm_utils_graph_rag/services/)).

| Result | Value |
|---|---|
| Distilled Qwen3-0.6B, eval loss on STaRK-PrimeKG (129k nodes, 8.1M edges) | **0.3680** after 120 steps |
| Serving footprint: Gemini 3.6 Flash (5 agents) vs. distilled student | ~4.8 s/query (cloud API) → **~0.3 s/query, ~1.2 GB VRAM** |
| STaRK-Amazon, 1,640 queries: lexical BM25 vs. dense embeddings | Hit@1 **0.5640** vs 0.4713 · MRR **0.6544** vs 0.5745 |

📄 **Report:** [`report_20260905.pdf`](report_20260905.pdf) (ACL format), by Nguyen Hoai Nam, Pham Cung Le Nhan Vu and Nguyen Khoa Tan Tien.
🗂️ **Full distillation pipeline** (trajectory mining, QLoRA fine-tuning, evaluation notebooks): archived at [`ark/` @ f5d98fb](https://github.com/nhanvu10092001/graph_rag/tree/f5d98fb9dd003455cc98d58d31145a0221f08c15/ark).

---

## About the LLM Utils framework

**LLM Utils** is a modular, high-performance RAG (Retrieval-Augmented Generation) and multi-agent AI framework. It features vector & hybrid search over PostgreSQL `pgvector`, second-stage reranking (CrossEncoder, FlashRank, LLM), document parsing with local PaddleOCR-VL vision OCR, self-hosted nomic embeddings via vLLM, and an interactive React 19 interface.

---

## 🏗️ Architecture Overview

```
                                  ┌──────────────────┐
                                  │   React 19 UI    │
                                  │   (Port 3000)    │
                                  └────────┬─────────┘
                                           │ (REST / WebSockets)
                                           ▼
                                  ┌──────────────────┐
                                  │  Express Proxy   │
                                  └────────┬─────────┘
                                           │
                                           ▼
 ┌─────────────────────────────────────────────────────────────────────────────┐
 │                         FastAPI Backend (Port 8000)                         │
 │                                                                             │
 │ ┌──────────────────┐    ┌──────────────────┐    ┌─────────────────────────┐ │
 │ │  LangGraph Agent │    │ Vector RAG Core  │    │  Doc Parsing & OCR      │ │
 │ └──────────────────┘    └──────────────────┘    └─────────────────────────┘ │
 └──────┬─────────────────────────────────────────────────────┬────────────────┘
        │                                                     │
        ├─────────────────────────────────────────────────────┤
        ▼                                                     ▼
┌───────────────┐                                     ┌───────────────┐
│ PostgreSQL 15 │                                     │   MinIO S3    │
│  (pgvector)   │                                     │ (Doc Storage) │
└───────────────┘                                     └───────────────┘
        ▲                                                     ▲
        │                                                     │
 ┌──────┴─────────────────────────────────────────────────────┴────────────────┐
 │                      Local Model Serving (vLLM on GPU)                      │
 │                                                                             │
 │ ┌────────────────────────────────────┐ ┌──────────────────────────────────┐ │
 │ │ nomic-embed-text-v1.5 (Port 8082)  │ │   PaddleOCR-VL-1.5 (Port 8083)   │ │
 │ └────────────────────────────────────┘ └──────────────────────────────────┘ │
 └─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start with Docker Compose (Recommended)

Run the entire RAG stack (PostgreSQL with pgvector, MinIO, vLLM Embedding, vLLM PaddleOCR-VL, FastAPI Backend, React Frontend) in isolated Docker containers with a single command.

### Step 1: Environment Setup

Clone the repository and create your Docker environment file from the provided template:

```bash
git clone https://github.com/nhanvu10092001/graph_rag.git
cd graph_rag
cp .env.docker.example .env
```

### Step 2: Configure API Key

Open `.env` in your text editor and set your Anthropic or OpenAI API key:

```env
LLM_PROVIDER=claude
LLM_MODEL=claude-haiku-4-5-20251001
ANTHROPIC_API_KEY=sk-ant-your-actual-anthropic-api-key-here
```

### Step 3: Build & Launch Services

Start all containers in detached mode:

```bash
docker compose up --build -d
```

This command automatically launches:
1. **PostgreSQL 15 (pgvector)**: Relational document metadata and vector chunk embeddings storage.
2. **MinIO Object Storage**: S3-compatible raw file storage.
3. **vLLM Embeddings**: Serves `nomic-ai/nomic-embed-text-v1.5` on port `8082`.
4. **vLLM PaddleOCR-VL**: Serves `PaddlePaddle/PaddleOCR-VL-1.5` vision OCR on port `8083`.
5. **FastAPI Backend**: Executes database schema migrations (`alembic upgrade head`) and serves RAG agent APIs on port `8000`.
6. **React 19 Frontend**: Serves the interactive user interface on port `3000`.

---

## 💻 Local Development Setup

### Step 1: Launch Infrastructure Containers

Start PostgreSQL (`pgvector`) and MinIO databases:

```bash
docker compose up postgres minio -d
```

### Step 2: Install Monorepo Workspace Packages

Set up all Python workspace packages in `RAG_package`:

```bash
cd RAG_package
make setup-all
cd ..
```

### Step 3: Set Up and Run Backend (`BE/`)

```bash
cd BE
cp .env.example .env
uv run alembic upgrade head
uv run python main.py
```

The backend server will run at `http://localhost:8000`.

### Step 4: Set Up and Run Frontend (`FE/`)

```bash
cd FE
cp .env.example .env
npm install
npm run dev
```

The React frontend development server will run at `http://localhost:3000`.

---

## 🌐 Services & Dashboard URLs

| Service Name | Container Name | Host Port | Description & URL |
| :--- | :--- | :--- | :--- |
| **Frontend UI** | `graph_rag_frontend` | `3000` | [http://localhost:3000](http://localhost:3000) (Interactive RAG Chat Interface) |
| **FastAPI Backend** | `graph_rag_backend` | `8000` | [http://localhost:8000/docs](http://localhost:8000/docs) (Swagger API Documentation) |
| **MinIO Console** | `graph_rag_minio` | `9001` / `9000` | [http://localhost:9001](http://localhost:9001) (Auth: `minioadmin` / `minioadmin`) |
| **vLLM Embedding** | `graph_rag_embedding` | `8082` | [http://localhost:8082/health](http://localhost:8082/health) (`nomic-ai/nomic-embed-text-v1.5`) |
| **vLLM PaddleOCR-VL** | `graph_rag_paddleocr` | `8083` | [http://localhost:8083/health](http://localhost:8083/health) (`PaddlePaddle/PaddleOCR-VL-1.5`) |
| **PostgreSQL DB** | `graph_rag_postgres` | `5432` | `postgresql://postgres:postgres@localhost:5432/graph_rag_db` |

---

## 📄 License

This repository is licensed under the Apache 2.0 License.
