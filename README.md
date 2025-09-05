# AI Assistant Service

A FastAPI-based AI assistant service providing REST API endpoints.

## Project Structure

```
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI giriş noktası
│   ├── api/
│   │   ├── __init__.py
│   │   └── health.py        # Servis durumu endpoints
│   └── core/
│       └── config.py        # Yapılandırma ayarları
├── requirements.txt         # Python bağımlılıkları
└── README.md               # Dokümantasyon
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Service

```bash
python -m app.main
```

The service will be available at http://localhost:8000

## API Endpoints

- `GET /api/v1/health` - Health check endpoint

## Configuration

Create a `.env` file in the root directory to configure environment variables:

```env
DEBUG=false
HOST=0.0.0.0
PORT=8000
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
DATABASE_URL=your_database_url
```