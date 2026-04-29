import asyncio
import websockets
import json

# 1. PASTE YOUR SESSION ID HERE
SESSION_ID = "05d8538e-74de-47db-bb85-2989f9311f3b"

async def send_command():
    uri = "ws://localhost:8000/ws/voice"
    async with websockets.connect(uri) as ws:
        print("Connected to the Agent WebSocket!")
        
        # 2. THE COMMAND WE WANT THE AGENT TO EXECUTE
        # Let's test the Vision Agent by asking it to click the top story
        payload = {
            "type": "transcript",
            "text": "click the first story about IPv6", 
            "session_id": SESSION_ID
        }
        
        await ws.send(json.dumps(payload))
        print(f"Sent command: {payload['text']}")
        
        # Wait for the immediate ACK from the server
        ack = await ws.recv()
        print(f"Server ACK: {ack}")
        
        # Wait for the final execution result
        result = await ws.recv()
        print(f"Action Result: {json.loads(result)}")

if __name__ == "__main__":
    asyncio.run(send_command())