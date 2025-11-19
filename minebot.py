"""
Pipecat Phone AI Assistant with Twilio + Azure - OUTBOUND CALLS
FIXED VERSION - Proper WebSocket connection handling

Setup:
1. Install: uv pip install python-multipart
2. Configure .env with all keys
3. Run: uv run bot.py
4. Make calls: POST http://YOUR-IP:8000/make-call with {"to": "+1234567890"}

IMPORTANT: 
- Use wss:// (not ws://) for WEBSOCKET_URL in production
- Ensure your server has valid SSL certificate or use ngrok
"""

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
from pipecat.services.azure import AzureSTTService, AzureTTSService
from pipecat.services.openai import OpenAILLMService
from pipecat.transports.network.fastapi_websocket import (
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

# Initialize Twilio client
twilio_client = Client(
    os.getenv("TWILIO_ACCOUNT_SID"),
    os.getenv("TWILIO_AUTH_TOKEN")
)

# Initialize FastAPI app
app = FastAPI()


class CallRequest(BaseModel):
    to: str  # Phone number in E.164 format


@app.get("/")
async def root():
    return {"status": "Phone AI Assistant is running (Twilio)"}


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.post("/make-call")
async def make_outbound_call(call_request: CallRequest):
    """
    Initiate an outbound call via Twilio.
    
    Example:
    curl -X POST http://YOUR-IP:8000/make-call \
         -H "Content-Type: application/json" \
         -d '{"to": "+1234567890"}'
    """
    try:
        phone_number = call_request.to
        logger.info(f"📞 Initiating outbound call to {phone_number}")
        
        base_url = os.getenv("BASE_URL", "http://13.232.157.16:8000")
        
        # CRITICAL: Use GET method for TwiML endpoints
        call = twilio_client.calls.create(
            to=phone_number,
            from_=os.getenv("TWILIO_PHONE_NUMBER"),
            url=f"{base_url}/call-connect",
            method="GET",  # Added: Twilio default is POST but GET is more reliable
            status_callback=f"{base_url}/call-status",
            status_callback_event=["initiated", "ringing", "answered", "completed"],
            status_callback_method="POST"
        )
        
        logger.info(f"✅ Call initiated - SID: {call.sid}")
        logger.info(f"📋 TwiML URL: {base_url}/call-connect")
        
        return {
            "success": True,
            "call_sid": call.sid,
            "to": phone_number,
            "status": "initiated",
            "twiml_url": f"{base_url}/call-connect"
        }
        
    except Exception as e:
        logger.error(f"❌ Error making call: {str(e)}")
        return {"success": False, "error": str(e)}


@app.get("/call-connect")
@app.post("/call-connect")
async def call_connect(request: Request):
    """
    TwiML endpoint - called when recipient answers the phone.
    Returns TwiML to connect call to WebSocket.
    Support both GET and POST methods.
    """
    logger.info("=" * 60)
    logger.info("📱 /call-connect endpoint HIT - Call answered!")
    logger.info("=" * 60)
    
    # Log request details for debugging
    logger.info(f"Request method: {request.method}")
    logger.info(f"Request headers: {dict(request.headers)}")
    
    websocket_url = os.getenv("WEBSOCKET_URL", "wss://13.232.157.16:8000/ws")
    logger.info(f"🔗 Connecting to WebSocket: {websocket_url}")
    
    # IMPORTANT: Twilio requires wss:// (secure WebSocket) in production
    if websocket_url.startswith("ws://") and "localhost" not in websocket_url:
        logger.warning("⚠️  WARNING: Using ws:// instead of wss:// - this may fail in production!")
        logger.warning("⚠️  Consider using ngrok or a proper SSL certificate")
    
    response = VoiceResponse()
    connect = Connect()
    stream = Stream(url=websocket_url)
    connect.append(stream)
    response.append(connect)
    
    twiml_str = str(response)
    logger.info(f"📤 Returning TwiML:\n{twiml_str}")
    
    return Response(content=twiml_str, media_type="application/xml")


@app.post("/call-status")
async def call_status(request: Request):
    """
    Twilio webhook for call status updates.
    """
    try:
        form_data = await request.form()
        call_sid = form_data.get("CallSid", "Unknown")
        call_status = form_data.get("CallStatus", "Unknown")
        
        logger.info(f"📊 Call {call_sid} status: {call_status}")
        
        # Log additional details for debugging
        if call_status == "failed":
            logger.error(f"❌ Call failed. Details: {dict(form_data)}")
        
        return Response(status_code=200)
        
    except Exception as e:
        logger.error(f"Error in call_status: {str(e)}")
        return Response(status_code=200)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for Twilio Media Streams.
    Handles the actual voice conversation with AI.
    """
    logger.info("=" * 60)
    logger.info("🔌 WebSocket connection attempt received!")
    logger.info("=" * 60)
    
    await websocket.accept()
    logger.info("✅ WebSocket connection ACCEPTED")
    
    # Parse Twilio WebSocket data
    transport_type, call_data = await parse_telephony_websocket(websocket)
    stream_sid = call_data.get("stream_id")
    call_sid = call_data.get("call_id")
    
    logger.info(f"📞 Twilio call connected!")
    logger.info(f"   Stream SID: {stream_sid}")
    logger.info(f"   Call SID: {call_sid}")
    
    try:
        # Create FastAPI WebSocket transport with Twilio serializer
        transport = FastAPIWebsocketTransport(
            websocket=websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                add_wav_header=False,  # Twilio doesn't need WAV headers
                vad_enabled=True,
                vad_analyzer=SileroVADAnalyzer(),
                vad_audio_passthrough=True,
                serializer=TwilioFrameSerializer(
                    stream_sid=stream_sid,
                    call_sid=call_sid,
                    account_sid=os.getenv("TWILIO_ACCOUNT_SID"),
                    auth_token=os.getenv("TWILIO_AUTH_TOKEN"),
                ),
            ),
        )
        
        logger.info("🎤 Initializing AI services...")
        
        # Initialize AI services
        stt = AzureSTTService(
            api_key=os.getenv("AZURE_SPEECH_API_KEY"),
            region=os.getenv("AZURE_SPEECH_REGION"),
            language="en-US",
        )
        
        tts = AzureTTSService(
            api_key=os.getenv("AZURE_SPEECH_API_KEY"),
            region=os.getenv("AZURE_SPEECH_REGION"),
            voice="en-US-JennyNeural",
        )
        
        llm = OpenAILLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-4o-mini",
        )
        
        logger.info("✅ AI services initialized")
        
        # System prompt for phone conversation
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
        
        # Create context and aggregator
        context = OpenAILLMContext(messages)
        context_aggregator = llm.create_context_aggregator(context)
        
        logger.info("🔧 Building pipeline...")
        
        # Build the pipeline
        pipeline = Pipeline([
            transport.input(),           # Audio from caller
            stt,                         # Speech-to-Text (Azure)
            context_aggregator.user(),   # Add to conversation context
            llm,                         # Generate response (OpenAI)
            tts,                         # Text-to-Speech (Azure)
            transport.output(),          # Audio back to caller
            context_aggregator.assistant(),  # Store assistant response
        ])
        
        # Create pipeline task with 8kHz audio (Twilio's format)
        task = PipelineTask(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=8000,  # Twilio uses 8kHz
                audio_out_sample_rate=8000,
                allow_interruptions=True,
                enable_metrics=True,
            ),
        )
        
        logger.info("✅ Pipeline built successfully")
        
        # Event: when client connects
        @transport.event_handler("on_client_connected")
        async def on_client_connected(transport, client):
            logger.info("💬 Caller fully connected - starting conversation")
            
            # Greet the person
            messages.append({
                "role": "system",
                "content": "Greet the person warmly and briefly introduce yourself as an AI assistant. Ask how you can help them."
            })
            await task.queue_frames([LLMMessagesFrame(messages)])
        
        # Event: when client disconnects
        @transport.event_handler("on_client_disconnected")
        async def on_client_disconnected(transport, client):
            logger.info("👋 Caller disconnected")
            await task.queue_frames([EndFrame()])
        
        # Run the pipeline
        logger.info("🚀 Starting pipeline runner...")
        runner = PipelineRunner()
        await runner.run(task)
        
    except Exception as e:
        logger.error(f"❌ Error in WebSocket handler: {str(e)}")
        logger.exception(e)
    finally:
        logger.info("🧹 WebSocket session ended")
        logger.info("=" * 60)


if __name__ == "__main__":
    logger.info("=" * 60)
    logger.info("📱 Phone AI Assistant Starting...")
    logger.info("=" * 60)
    
    # Check environment variables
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
        logger.error(f"❌ Missing variables: {', '.join(missing)}")
        exit(1)
    
    logger.info("✅ Environment configured")
    logger.info(f"📞 Twilio: {os.getenv('TWILIO_PHONE_NUMBER')}")
    logger.info(f"🔗 WebSocket: {os.getenv('WEBSOCKET_URL')}")
    logger.info(f"🌐 Base URL: {os.getenv('BASE_URL')}")
    
    # Check WebSocket URL format
    ws_url = os.getenv('WEBSOCKET_URL', '')
    if ws_url.startswith('ws://') and 'localhost' not in ws_url:
        logger.warning("=" * 60)
        logger.warning("⚠️  WARNING: Using ws:// instead of wss://")
        logger.warning("⚠️  Twilio requires secure WebSocket (wss://) in production")
        logger.warning("⚠️  Solution: Use ngrok or configure SSL certificate")
        logger.warning("=" * 60)
    
    logger.info("=" * 60)
    logger.info("✨ Ready to make calls!")
    logger.info("")
    logger.info("📋 To make a call:")
    logger.info("  curl -X POST http://YOUR-IP:8000/make-call \\")
    logger.info("       -H 'Content-Type: application/json' \\")
    logger.info("       -d '{\"to\": \"+1234567890\"}'")
    logger.info("=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")