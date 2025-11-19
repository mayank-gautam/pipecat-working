import os
from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMMessagesFrame, EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.azure.stt import AzureSTTService
from pipecat.services.azure.tts import AzureTTSService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.runner.utils import parse_telephony_websocket

from fastapi import FastAPI, Request, Response, WebSocket
from pydantic import BaseModel
import uvicorn
from twilio.rest import Client
from twilio.twiml.voice_response import VoiceResponse, Connect, Stream

load_dotenv(override=True)

AZURE_SPEECH_API_KEY = os.getenv("AZURE_SPEECH_API_KEY")
AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER")
WEBSOCKET_URL = os.getenv("WEBSOCKET_URL", "wss://localhost:8000/ws")
BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")

twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
app = FastAPI()


class CallRequest(BaseModel):
    to: str


@app.get("/")
async def root():
    return {"status": "Phone AI Assistant is running (Twilio)"}


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.post("/make-call")
async def make_outbound_call(call_request: CallRequest):
    try:
        phone_number = call_request.to
        
        call = twilio_client.calls.create(
            to=phone_number,
            from_=TWILIO_PHONE_NUMBER,
            url=f"{BASE_URL}/call-connect",
            method="GET",
            status_callback=f"{BASE_URL}/call-status",
            status_callback_event=["initiated", "ringing", "answered", "completed"],
            status_callback_method="POST"
        )
        
        return {
            "success": True,
            "call_sid": call.sid,
            "to": phone_number,
            "status": "initiated",
            "twiml_url": f"{BASE_URL}/call-connect"
        }
        
    except Exception as e:
        logger.error(f"Error making call: {str(e)}")
        return {"success": False, "error": str(e)}


@app.get("/call-connect")
@app.post("/call-connect")
async def call_connect(request: Request):
    response = VoiceResponse()
    connect = Connect()
    stream = Stream(url=WEBSOCKET_URL)
    connect.append(stream)
    response.append(connect)
    
    return Response(content=str(response), media_type="application/xml")


@app.post("/call-status")
async def call_status(request: Request):
    try:
        form_data = await request.form()
        return Response(status_code=200)
    except Exception as e:
        logger.error(f"Error in call_status: {str(e)}")
        return Response(status_code=200)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    transport_type, call_data = await parse_telephony_websocket(websocket)
    stream_sid = call_data.get("stream_id")
    call_sid = call_data.get("call_id")
    
    try:
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,
                vad_enabled=True,
                vad_analyzer=SileroVADAnalyzer(),
                vad_audio_passthrough=True,
                serializer=TwilioFrameSerializer(
                    stream_sid=stream_sid,
                    call_sid=call_sid,
                    account_sid=TWILIO_ACCOUNT_SID,
                    auth_token=TWILIO_AUTH_TOKEN,
                ),
            ),
        )
        
        stt = AzureSTTService(
            api_key=AZURE_SPEECH_API_KEY,
            region=AZURE_SPEECH_REGION,
            language="en-US",
        )
        
        tts = AzureTTSService(
            api_key=AZURE_SPEECH_API_KEY,
            region=AZURE_SPEECH_REGION,
            voice="en-US-JennyNeural",
        )
        
        llm = OpenAILLMService(
            api_key=OPENAI_API_KEY,
            model="gpt-4o-mini",
        )
        
        messages = [
            {
                "role": "system",
                "content": """You are a friendly AI assistant making an outbound phone call.

Guidelines:
- Keep responses VERY concise (1-2 sentences max)
- Speak naturally and conversationally
- Be warm and polite
- Introduce yourself briefly when call starts
- Ask clear, simple questions
- Listen actively and acknowledge what the person says

Remember: This is a phone call, so be natural and respectful of their time!"""
            }
        ]
        
        context = OpenAILLMContext(messages)
        context_aggregator = llm.create_context_aggregator(context)
        
        pipeline = Pipeline([
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ])
        
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=8000,
                audio_out_sample_rate=8000,
                allow_interruptions=True,
                enable_metrics=True,
            ),
        )
        
        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            messages.append({
                "role": "system",
                "content": "Greet the person warmly and briefly introduce yourself as an AI assistant. Ask how you can help them."
            })
            await task.queue_frames([LLMMessagesFrame(messages)])
        
        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            await task.queue_frames([EndFrame()])
        
        runner = PipelineRunner()
        await runner.run(task)
        
    except Exception as e:
        logger.error(f"Error in WebSocket handler: {str(e)}")
        logger.exception(e)


if __name__ == "__main__":
    required_vars = [
        "AZURE_SPEECH_API_KEY",
        "AZURE_SPEECH_REGION",
        "OPENAI_API_KEY",
        "TWILIO_ACCOUNT_SID",
        "TWILIO_AUTH_TOKEN",
        "TWILIO_PHONE_NUMBER",
        "WEBSOCKET_URL",
        "BASE_URL"
    ]
    
    missing = [var for var in required_vars if not os.getenv(var)]
    if missing:
        logger.error(f"Missing variables: {', '.join(missing)}")
        exit(1)
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")