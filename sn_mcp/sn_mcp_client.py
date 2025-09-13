import asyncio
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional
from mcp import ClientSession
from mcp.client.sse import sse_client

class SNMCPClient:
    def __init__(self, server_url: str, headers: Optional[Dict[str, Any]] = None):
        self.server_url = server_url
        self.headers = headers or {}
        self.session = None
        self.tools = {}
        self._read = None
        self._write = None
        self._sse_context = None
        self._session_context = None
        self._connected = False
    
    async def connect(self):
        """Establish persistent connection to SSE server"""
        try:
            # Create SSE connection
            self._sse_context = sse_client(
                url=self.server_url,
                headers=self.headers,
                timeout=5,
                sse_read_timeout=300
            )
            
            # Enter SSE context
            self._read, self._write = await self._sse_context.__aenter__()
            
            # Create MCP session
            self._session_context = ClientSession(self._read, self._write)
            self.session = await self._session_context.__aenter__()
            
            # Discover tools
            await self.discover_tools()
            self._connected = True
            
            return True
            
        except Exception as e:
            await self.disconnect()
            raise Exception(f"Failed to connect to MCP server: {e}")
    
    async def disconnect(self):
        """Clean up connections"""
        self._connected = False
        
        if self._session_context:
            try:
                await self._session_context.__aexit__(None, None, None)
            except:
                pass
            self._session_context = None
            self.session = None
        
        if self._sse_context:
            try:
                await self._sse_context.__aexit__(None, None, None)
            except:
                pass
            self._sse_context = None
            self._read = None
            self._write = None
    
    async def discover_tools(self):
        """Discover available MCP tools"""
        if not self.session:
            raise Exception("Not connected to MCP server")
        
        tools_response = await self.session.list_tools()
        self.tools = {tool.name: tool for tool in tools_response.tools}
        print(f"Discovered {len(self.tools)} tools: {list(self.tools.keys())}")
    
    async def call_tool(self, name: str, arguments: Dict[str, Any]):
        """Call a specific MCP tool"""
        if not self._connected or not self.session:
            raise Exception("Not connected to MCP server")
        
        if name not in self.tools:
            raise Exception(f"Tool '{name}' not found. Available tools: {list(self.tools.keys())}")
        
        try:
            result = await self.session.call_tool(name, arguments)
            return result
        except Exception as e:
            raise Exception(f"Tool call failed: {e}")
    
    def is_connected(self) -> bool:
        return self._connected
    
    async def __aenter__(self):
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.disconnect()

# Global client instances per cluster
_mcp_clients: Dict[str, SNMCPClient] = {}
_cluster_configs: Dict[str, Dict[str, Any]] = {}

def load_cluster_configs(config_path: str = "sn_mcp_connections.yaml") -> Dict[str, Dict[str, Any]]:
    """Load cluster configurations from YAML file"""
    try:
        config_file = Path(config_path)
        if not config_file.exists():
            print(f"Config file {config_path} not found, using default localhost config")
            return {
                "localhost": {
                    "server_url": "http://localhost:9090/mcp/sse",
                    "headers": {}
                }
            }
        
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
            return config.get('clusters', {})
    except Exception as e:
        print(f"Error loading cluster configs: {e}")
        return {
            "localhost": {
                "server_url": "http://localhost:9090/mcp/sse", 
                "headers": {}
            }
        }

async def initialize_mcp_clients(config_path: str = "sn_mcp_connections.yaml"):
    """Initialize MCP clients for all configured clusters during startup"""
    global _mcp_clients, _cluster_configs
    
    _cluster_configs = load_cluster_configs(config_path)
    
    for cluster_name, config in _cluster_configs.items():
        try:
            print(f"Initializing MCP client for cluster: {cluster_name}")
            
            client = SNMCPClient(
                server_url=config["server_url"],
                headers=config.get("headers", {})
            )
            
            await client.connect()
            _mcp_clients[cluster_name] = client
            
            print(f"Successfully connected to cluster {cluster_name}")
            
        except Exception as e:
            print(f"Failed to connect to cluster {cluster_name}: {e}")
            # Don't delete from _mcp_clients, just set to None so we can retry later
            _mcp_clients[cluster_name] = None # type: ignore

async def get_mcp_client(cluster: str = "localhost") -> SNMCPClient:
    """Get MCP client instance for specific cluster"""
    global _mcp_clients, _cluster_configs
    
    if cluster not in _cluster_configs:
        raise Exception(f"Cluster '{cluster}' not found in configuration. Available clusters: {list(_cluster_configs.keys())}")
    
    if cluster not in _mcp_clients or not _mcp_clients[cluster].is_connected():
        # Reconnect if needed
        config = _cluster_configs[cluster]
        
        # Clean up old client if exists
        if cluster in _mcp_clients and _mcp_clients[cluster]:
            await _mcp_clients[cluster].disconnect()
        
        # Create new client for this cluster
        _mcp_clients[cluster] = SNMCPClient(
            server_url=config["server_url"],
            headers=config.get("headers", {})
        )
        
        # Connect
        await _mcp_clients[cluster].connect()
    
    return _mcp_clients[cluster]

async def cleanup_mcp_client(cluster: Optional[str] = None):
    """Cleanup client for specific cluster or all clusters"""
    global _mcp_clients
    
    if cluster:
        if cluster in _mcp_clients and _mcp_clients[cluster]:
            await _mcp_clients[cluster].disconnect()
            del _mcp_clients[cluster]
    else:
        # Cleanup all clusters
        for cluster_name, client in _mcp_clients.items():
            if client:
                await client.disconnect()
        _mcp_clients.clear()

def get_available_clusters() -> List[str]:
    """Get list of available cluster names"""
    return list(_cluster_configs.keys())
