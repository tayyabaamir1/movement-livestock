import networkx as nx
from matplotlib import pyplot as plt


shortest_path = nx.shortest_path(G, "Brook Farm", "Meadow Farm", weight="weight")
centrality = nx.eigenvector_centrality(G, weight="weight")
communities = nx.community.louvain_communities(G.to_undirected(), weight="weight")

plt.figure(figsize=(20, 15))

# Try different layout algorithms with better spacing
# Option 1: Kamada-Kawai layout (often better than spring for small-medium graphs)
pos = nx.kamada_kawai_layout(G)

# Alternative layouts you can try:
# pos = nx.spring_layout(G, k=25, iterations=300, seed=42)  # More aggressive spring layout
# pos = nx.random_layout(G, seed=42)  # Random positions
# pos = nx.shell_layout(G)         # Concentric circles by node type
# pos = nx.spiral_layout(G)        # Spiral arrangement

# For hierarchical layout (farms -> markets -> abattoirs), you could try:
# pos = nx.nx_agraph.graphviz_layout(G, prog='dot')  # Requires pygraphviz

# Get edge weights for thickness
edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
# Normalize weights for better visualization
max_weight = max(edge_weights) if edge_weights else 1
normalized_weights = [w / max_weight * 5 for w in edge_weights]  # Scale to 0-5

# Draw edges first (so they appear behind nodes)
nx.draw_networkx_edges(
    G,
    pos,
    width=normalized_weights,
    edge_color="lightgray",
    alpha=0.6,
    arrows=True,
    arrowsize=20,
)

# Get node types from the original dataframe
node_types = {}
for _, row in df.iterrows():
    if row["from_name"] not in node_types:
        node_types[row["from_name"]] = row["from_type"]
    if row["to_name"] not in node_types:
        node_types[row["to_name"]] = row["to_type"]

# Create node colors based on type
node_colors = []
for node in G.nodes():
    node_type = node_types.get(node, "unknown")
    if node_type == "farm":
        node_colors.append("lightgreen")
    elif node_type == "market":
        node_colors.append("orange")
    elif node_type == "abattoir":
        node_colors.append("red")
    else:
        node_colors.append("gray")

# Draw nodes with size based on degree
node_sizes = [G.degree(node) * 150 for node in G.nodes()]  # Increased size
nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors, alpha=0.8)

# Create labels with node names and types
node_labels = {}
for node in G.nodes():
    node_type = node_types.get(node, "unknown")
    # Shorten long names for better display
    short_name = node.split(" - ")[0] if " - " in node else node
    if len(short_name) > 15:
        short_name = short_name[:12] + "..."
    node_labels[node] = f"{short_name}\n({node_type})"

# Add node labels
nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=6, font_weight="bold")

plt.title(
    f"Cow Movement Network\n(Node size = trading activity, Edge thickness = trade frequency)\n"
    f"Green=Farm, Orange=Market, Red=Abattoir | Showing only {target_animal} trades"
)
plt.axis("off")
plt.tight_layout()
plt.show()
