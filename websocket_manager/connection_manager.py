from typing import Dict
import json
from fastapi import WebSocket

class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.log_connections: Dict[str, WebSocket] = {}

    def disconnect(self, user_thread_id: str):
        if user_thread_id in self.active_connections:
            del self.active_connections[user_thread_id]
        if user_thread_id in self.log_connections:
            del self.log_connections[user_thread_id]

    async def send_personal_message(self, message: dict, user_thread_id: str):
        if user_thread_id in self.active_connections:
            try:
                await self.active_connections[user_thread_id].send_text(json.dumps(message))
            except Exception as e:
                # Remove disconnected connection
                if user_thread_id in self.active_connections:
                    del self.active_connections[user_thread_id]

    async def send_log_message(self, log_message: str, user_thread_id: str):
        """Send log message to log WebSocket connection"""
        if user_thread_id in self.log_connections:
            try:
                await self.log_connections[user_thread_id].send_text(log_message)
            except Exception as e:
                # Remove disconnected log connection
                if user_thread_id in self.log_connections:
                    del self.log_connections[user_thread_id]

    def is_connected(self, user_thread_id: str) -> bool:
        return user_thread_id in self.active_connections

    def is_log_connected(self, user_thread_id: str) -> bool:
        return user_thread_id in self.log_connections
    
websocket_manager = ConnectionManager()