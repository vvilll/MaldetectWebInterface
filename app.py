import streamlit as st
import torch
import numpy as np
import os
import sys
import angr
import glob
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool

# Define GAT
class MalwareGAT(nn.Module):
    def __init__(self, in_channels=4, hidden_channels=32, num_classes=2, heads=4):
        super().__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=0.2)
        self.gat2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=0.2)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * 2, 32),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x, edge_index, batch):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=0.2, training=self.training)

        x = self.gat2(x, edge_index)
        x = F.elu(x)

        graph_emb = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.classifier(graph_emb)

#load model saved by train.py
@st.cache_resource
def load_model(_graph_data):
    model = MalwareGAT()
    model.load_state_dict(torch.load("best_malware_gat.pt"))
    return model

#convert image to graph data
def convert_file(user_file):
    # Extract CFG
    project = angr.Project(user_file, auto_load_libs=False)
    cfg = project.analyses.CFGFast()

    nodes = []
    edges = []
    node_ids = {}

    # Extract nodes
    for node in cfg.graph.nodes():

        if node.size is None or node.size <= 0:
            continue

        if not project.loader.main_object.contains_addr(node.addr):
            continue

        if node.instruction_addrs is None:
            raise ValueError('Missing instruction addresses')

        node_id = len(nodes)
        node_ids[node] = node_id

        block_bytes = project.loader.memory.load(node.addr, node.size)

        instructions = []
        for address in node.instruction_addrs:
            instructions.append(hex(address))

        nodes.append({
            'id': node_id,
            'address': hex(node.addr),
            'size': node.size,
            'bytes_hex': block_bytes.hex(),
            'instruction_addrs': instructions
        })

    # Extract edges
    for source, target in cfg.graph.edges():
        if source in node_ids and target in node_ids:
            edges.append([node_ids[source], node_ids[target]])

    if not nodes:
        raise ValueError('No basic blocks found')

    # Count incoming and outgoing arrows for each node.
    in_degree = [0] * len(nodes)
    out_degree = [0] * len(nodes)
    for source, target in edges:
        out_degree[source] += 1
        in_degree[target] += 1

    # Four features for each node
    features = []
    for node in nodes:
        node_id = node['id']
        features.append([
            node['size'],
            len(node['instruction_addrs']),
            in_degree[node_id],
            out_degree[node_id]
        ])

    x = torch.tensor(features, dtype=torch.float)
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index), nodes, edges

#run the converted user uploaded file through the trained GAT
def test_data_model(graph_data):
    labels = {0: "Benign", 1: "Malicious"}
    dataset, all_preds = [], []   
    dataset.append(graph_data)
    model = load_model(graph_data)
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            out = model(batch.x, batch.edge_index, batch.batch)
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
    return labels[all_preds[0]]


st.header("MalDetect")
st.text("Analyze a Windows PE using Maldetect, a graph attection network malware analyzer.")
uploaded_file = st.file_uploader("Choose a file")
if uploaded_file is not None:
    data, nodes, edges = convert_file(uploaded_file)
    results = test_data_model(data)
    st.write("The file is: ", results)
    st.write("Nodes: ", len(nodes))
    st.write("Edges: ", len(edges))
