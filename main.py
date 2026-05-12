import time
import uuid
import logging

import anyio
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field

# 从你刚才写好的模块里导入核心工作流！
# 重点：这就是模块化编程的魅力，底层逻辑完全复用！
from agent import agentic_rag_pipeline

logger = logging.getLogger("enterprise_rag")
logging.basicConfig(
    level = logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

# 1. 实例化 FastAPI 应用
app = FastAPI(
    title="企业级自反思 RAG API",
    description="基于 Agentic 工作流与本地向量库的智能问答引擎",
    version="1.0.0"
)

# 2. 定义前端传过来的数据格式 (Pydantic 校验)
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, description="用户问题")
    max_retries: int = Field(3, ge=1, le=5, description="最大重试次数（防止无限循环）")

# 3. 定义返回给前端的数据格式
class ChatResponse(BaseModel):
    request_id: str = Field(..., description="请求唯一ID，便于日志排障")
    code: int
    message: str
    answer: str
    cost_time: float = Field(..., description="接口耗时（秒）")

# 4. 暴露 POST 接口
@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    
    logger.info("[API recv] request_id=%s query=%s", request_id, request.query)

    try:
        # 调用你的核心大脑！
        final_answer = await anyio.to_thread.run_sync(
            agentic_rag_pipeline,
            request.query,
            request.max_retries,
        )
        
        cost_time = round(time.perf_counter() - start, 3)
        logger.info("[API done] request_id=%s cost_time=%.3fs", request_id, cost_time)
        
        return ChatResponse(
            request_id=request_id,
            code=200,
            message="success",
            answer=final_answer,
            cost_time=cost_time,
        )
        
    except Exception as e:
        cost_time = round(time.perf_counter() - start, 3)
        logger.exception("[API error] request_id=%s cost_time=%.3fs err=%s", request_id, cost_time, str(e))
        # 兜底容灾处理，保证服务不挂
        return ChatResponse(
            request_id=request_id,
            code=500,
            message=f"服务器内部错误: {str(e)}",
            answer="",
            cost_time=cost_time,
        )

# 5. 启动服务器的入口
if __name__ == "__main__":
    logger.info("🚀 启动 FastAPI 服务器中...")
    # 使用 uvicorn 启动，监听本地 8000 端口
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)