from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
import os

# Load environment variables
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for grading
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenAI client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://aipipe.org/openai/v1"
)


# -------- Request Model --------
class CommentRequest(BaseModel):
    comment: str


# -------- Response Model --------
class CommentResponse(BaseModel):
    sentiment: str
    rating: int


@app.post("/comment", response_model=CommentResponse)
def analyze_comment(request: CommentRequest):

    if not request.comment.strip():
        raise HTTPException(status_code=400, detail="Comment cannot be empty")

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a sentiment analysis API. "
                               "Return ONLY valid JSON with keys: sentiment and rating. "
                               "sentiment must be positive, negative, or neutral. "
                               "rating must be integer 1 to 5."
                },
                {
                    "role": "user",
                    "content": request.comment
                }
            ],
            temperature=0
        )

        content = response.choices[0].message.content

        import json
        parsed = json.loads(content)

        # Pydantic enforces schema automatically
        return CommentResponse(**parsed)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))