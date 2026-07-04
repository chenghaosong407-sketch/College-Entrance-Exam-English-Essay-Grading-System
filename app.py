# -*- coding: utf-8 -*-
"""
新高考全国一卷英语作文智能批改系统 —— 后端服务

流程：
  1. POST /api/ocr    上传作文照片（可多张）→ Claude 视觉模型精准转录（处理涂改/插入）
  2. POST /api/grade  提交转录文本（或直接粘贴的文本）→ 流式返回完整批改报告

运行：
  export ANTHROPIC_API_KEY=sk-ant-...
  uvicorn app:app --host 0.0.0.0 --port 8000
"""
import base64
import os
from typing import List

import anthropic
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from prompts import (
    OCR_SYSTEM_PROMPT,
    build_grading_system_prompt,
    build_grading_user_prompt,
)

MODEL = os.environ.get("GRADER_MODEL", "claude-opus-4-8")

ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # API 单图上限约 5MB
MAX_IMAGES = 4

app = FastAPI(title="新高考英语作文智能批改系统")
client = anthropic.Anthropic()

# 批改的 system prompt 固定不变，加 cache_control 以命中提示词缓存，降低多次批改成本
GRADING_SYSTEM = [
    {
        "type": "text",
        "text": build_grading_system_prompt(),
        "cache_control": {"type": "ephemeral"},
    }
]


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/api/ocr")
async def ocr(images: List[UploadFile] = File(...)):
    """识别手写作文照片，返回忠实转录（保留学生错误，处理涂改）。"""
    if len(images) > MAX_IMAGES:
        return JSONResponse(
            status_code=400, content={"error": f"最多上传 {MAX_IMAGES} 张图片"}
        )

    content = []
    for img in images:
        media_type = img.content_type
        if media_type not in ALLOWED_IMAGE_TYPES:
            return JSONResponse(
                status_code=400,
                content={"error": f"不支持的图片格式：{media_type}，请上传 JPG/PNG/WebP"},
            )
        data = await img.read()
        if len(data) > MAX_IMAGE_BYTES:
            return JSONResponse(
                status_code=400,
                content={"error": f"图片 {img.filename} 超过 5MB，请压缩后重试"},
            )
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64.standard_b64encode(data).decode("utf-8"),
                },
            }
        )
    content.append(
        {
            "type": "text",
            "text": "请按转录规则精准转录这份手写英语作文（多张图按顺序为同一篇作文的连续页面）。",
        }
    )

    try:
        with client.messages.stream(
            model=MODEL,
            max_tokens=8000,
            thinking={"type": "adaptive"},
            system=OCR_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        return JSONResponse(
            status_code=500, content={"error": "ANTHROPIC_API_KEY 未配置或无效"}
        )
    except anthropic.APIStatusError as e:
        return JSONResponse(
            status_code=502, content={"error": f"模型服务错误（{e.status_code}），请稍后重试"}
        )
    except anthropic.APIConnectionError:
        return JSONResponse(status_code=502, content={"error": "网络错误，请稍后重试"})

    text = "".join(b.text for b in message.content if b.type == "text")
    return {"text": text}


@app.post("/api/grade")
async def grade(
    essay_text: str = Form(...),
    essay_type: str = Form("auto"),
    grade_level: str = Form("auto"),
    task_material: str = Form(""),
):
    """流式返回批改报告（Markdown 纯文本分块）。"""
    if not essay_text.strip():
        return JSONResponse(status_code=400, content={"error": "作文内容为空"})

    user_prompt = build_grading_user_prompt(
        essay_text=essay_text,
        essay_type=essay_type,
        grade_level=grade_level,
        task_material=task_material,
    )

    def generate():
        try:
            with client.messages.stream(
                model=MODEL,
                max_tokens=32000,
                thinking={"type": "adaptive"},
                system=GRADING_SYSTEM,
                messages=[{"role": "user", "content": user_prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except anthropic.AuthenticationError:
            yield "\n\n> ⚠️ 服务端错误：ANTHROPIC_API_KEY 未配置或无效。"
        except anthropic.RateLimitError:
            yield "\n\n> ⚠️ 请求过于频繁，请稍等一分钟后重试。"
        except anthropic.APIStatusError as e:
            yield f"\n\n> ⚠️ 模型服务错误（{e.status_code}），请稍后重试。"
        except anthropic.APIConnectionError:
            yield "\n\n> ⚠️ 网络错误，批改中断，请重试。"

    return StreamingResponse(
        generate(),
        media_type="text/plain; charset=utf-8",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


app.mount("/static", StaticFiles(directory="static"), name="static")
