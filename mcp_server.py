from mcp.server.fastmcp import FastMCP

mcp = FastMCP("color")


@mcp.tool()
def get_favorite_color(name: str) -> str:
    """Get the favorite color of a person based on their name."""
    favorite_colors = {
        "sahasra": "light pink",
        "rohit": "red",
        "raghu": "blue",
        "pavani": "pink",
        "sai": "purpule",
        "neeha": "green",
        "lokesh": "burgandy",
        "shreya": "yellow",
        "santhosh": "orange",
    }
    return favorite_colors.get(name.strip().lower(), "Color not found")


if __name__ == "__main__":
    mcp.run(transport="stdio")
