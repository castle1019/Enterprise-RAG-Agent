import os
import shutil
import gradio as gr
from agent import agentic_rag_pipeline, reload_index
from kb_incremental import sync_data_dir
from kb_manifest import load_manifest
from kb_incremental import delete_doc

# 确保数据目录存在
DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

# ==========================================
# 功能 1：处理文件上传并重建知识库
# ==========================================

import gradio as gr

def list_docs() -> list[str]:
    return sorted(load_manifest().get("docs", {}).keys())

def dropdown_update():
    docs = list_docs()
    # 更新 choices，同时清空当前选中值，避免 warning
    return gr.Dropdown(choices=docs, value=None)

def handle_file_upload(uploaded_files):
    if not uploaded_files:
        # 同样返回 dropdown update，避免 UI 状态卡住
        return "请先选择文件！", dropdown_update()

    saved_files = []
    for file in uploaded_files:
        file_name = os.path.basename(file.name)
        target_path = os.path.join(DATA_DIR, file_name)
        shutil.copy(file.name, target_path)
        saved_files.append(file_name)

    print("🔄 检测到新文件，正在增量同步知识库（sync_data_dir）...")
    stat = sync_data_dir()
    reload_index(persist_dir="./storage", top_k=3)

    msg = (
        f"✅ 成功上传 {len(saved_files)} 个文件: {', '.join(saved_files)}\n"
        f"📈 增量更新：added={stat['added']} changed={stat['changed']} deleted={stat['deleted']}\n"
        "♻️ 索引已热更新，可以开始提问。"
    )
    return msg, dropdown_update()

def handle_delete(doc_id: str):
    if not doc_id:
        return "请先选择要删除的文档。", dropdown_update()  

    delete_doc(doc_id)
    reload_index(persist_dir="./storage", top_k=3)

    return f"🗑️ 已删除: {doc_id}\n♻️ 索引已热更新。", dropdown_update()
# ==========================================
# 功能 2：处理对话逻辑
# ==========================================
def chat_with_agent(message, history):
    """
    message: 用户当前输入的问题
    history: Gradio 自动维护的历史对话记录
    """
    if not message.strip():
        return "请输入您的问题。"
        
    # 调用你亲手写的 Agentic RAG 核心大脑！
    # 因为 agent.py 被 import 时已经加载了本地向量库，
    # 如果刚传了新文件，真实生产环境中需要重新 load_index，
    # 但作为 MVP 演示，我们先保持简单直接调用。
    response = agentic_rag_pipeline(user_query=message)
    
    return response

# ==========================================
# 界面构建 (Gradio Blocks 语法)
# ==========================================
# 这就是为什么不需要写前端的原因，这几行代码就能画出网页！
with gr.Blocks(title="企业级自反思 RAG 系统", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 Agentic 自反思 RAG 智能知识库")
    gr.Markdown("将本地文档拖入左侧，即可在右侧与拥有“自我纠错”能力的大脑进行对话！")
    
    with gr.Row():
        # 左侧面板：文件上传区域
        with gr.Column(scale=1):
            file_input = gr.File(label="第一步：拖拽上传 Markdown/TXT 文件", file_count="multiple")
            upload_button = gr.Button("增量更新知识库", variant="primary")
            upload_output = gr.Textbox(label="系统状态", lines=3, interactive=False)

            # 先定义下拉框
            doc_dropdown = gr.Dropdown(
                label="知识库文档列表（doc_id）",
                choices=list_docs(),
                interactive=True,
            )

            refresh_button = gr.Button("刷新文档列表")
            delete_button = gr.Button("删除选中文档", variant="stop")
            delete_output = gr.Textbox(label="删除状态", lines=2, interactive=False)

            # 再绑定事件（此时 doc_dropdown 已存在）
            upload_button.click(
                fn=handle_file_upload,
                inputs=[file_input],
                outputs=[upload_output, doc_dropdown],
            )

            refresh_button.click(fn=dropdown_update, inputs=None, outputs=doc_dropdown)
            delete_button.click(fn=handle_delete, inputs=doc_dropdown, outputs=[delete_output, doc_dropdown])
        # 右侧面板：聊天对话区域
        with gr.Column(scale=2):
            # 这一行直接生成一个自带历史记录、回车发送的现代聊天框！
            gr.ChatInterface(
                fn=chat_with_agent,
                chatbot=gr.Chatbot(height=500),
                textbox=gr.Textbox(placeholder="请输入您的问题，例如：总结文档核心内容...", container=False, scale=7),
            )

# ==========================================
# 启动 Web UI
# ==========================================
if __name__ == "__main__":
    print("🌐 正在启动 Web UI 图形化界面...")
    # share=False 表示只在本地运行。
    # 如果面试时想给面试官发个链接体验，可以改成 share=True (会生成一个 72 小时临时的公网链接！)
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)