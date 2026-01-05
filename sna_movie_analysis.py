"""
Social Network Analysis Pipeline for Movie Review Ecosystem
Analyzes Letterboxd reviews to understand user behavior, identify influential reviewers,
detect communities of taste, and build a graph-based recommendation system.
"""

import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import os
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib to use proper encoding for text rendering
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Try to import community detection libraries
try:
    import community.community_louvain as community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False
    print("Warning: python-louvain not available. Install with: pip install python-louvain")

try:
    from cdlib import algorithms
    LEIDEN_AVAILABLE = True
except ImportError:
    LEIDEN_AVAILABLE = False
    print("Warning: cdlib not available. Install with: pip install cdlib")

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


# ============================================================================
# 1. DATA LOADING & CLEANING
# ============================================================================

def load_data(letterboxd_path, metacritic_path, encoding='latin-1'):
    """
    Load both CSV files with proper encoding handling.
    
    Parameters:
    -----------
    letterboxd_path : str
        Path to Letterboxd reviews CSV
    metacritic_path : str
        Path to Metacritic reviews CSV
    encoding : str
        Encoding to use (default: 'latin-1')
    
    Returns:
    --------
    tuple : (letterboxd_df, metacritic_df)
    """
    print("Loading datasets...")
    
    # Check if files exist
    if not os.path.exists(letterboxd_path):
        raise FileNotFoundError(
            f"Letterboxd file not found: {letterboxd_path}\n"
            f"Please ensure the file exists in the 'archive/' directory.\n"
            f"Current working directory: {os.getcwd()}"
        )
    
    if not os.path.exists(metacritic_path):
        raise FileNotFoundError(
            f"Metacritic file not found: {metacritic_path}\n"
            f"Please ensure the file exists in the 'archive/' directory.\n"
            f"Current working directory: {os.getcwd()}"
        )
    
    # Try different encodings if the first one fails
    encodings = [encoding, 'utf-8', 'cp1252', 'iso-8859-1']
    
    for enc in encodings:
        try:
            # Try standard CSV reading first
            letterboxd_df = pd.read_csv(letterboxd_path, encoding=enc, low_memory=False)
            print(f"✓ Letterboxd data loaded with {enc} encoding: {letterboxd_df.shape}")
            break
        except (UnicodeDecodeError, FileNotFoundError) as e:
            if enc == encodings[-1]:
                raise e
            continue
        except pd.errors.ParserError:
            # Handle malformed CSV lines - try with Python engine and skip bad lines
            try:
                letterboxd_df = pd.read_csv(letterboxd_path, encoding=enc,
                                           on_bad_lines='skip', engine='python')
                print(f"✓ Letterboxd data loaded with {enc} encoding (some lines skipped): {letterboxd_df.shape}")
                break
            except Exception as e:
                if enc == encodings[-1]:
                    raise e
                continue
    
    for enc in encodings:
        try:
            # Try standard CSV reading first
            metacritic_df = pd.read_csv(metacritic_path, encoding=enc, low_memory=False)
            print(f"✓ Metacritic data loaded with {enc} encoding: {metacritic_df.shape}")
            break
        except (UnicodeDecodeError, FileNotFoundError) as e:
            if enc == encodings[-1]:
                raise e
            continue
        except pd.errors.ParserError:
            # Handle malformed CSV lines - try with Python engine and skip bad lines
            try:
                metacritic_df = pd.read_csv(metacritic_path, encoding=enc,
                                           on_bad_lines='skip', engine='python')
                print(f"✓ Metacritic data loaded with {enc} encoding (some lines skipped): {metacritic_df.shape}")
                break
            except Exception as e:
                if enc == encodings[-1]:
                    raise e
                continue
    
    return letterboxd_df, metacritic_df


def parse_rating(rating_str):
    """
    Parse special character ratings from Letterboxd.
    Counts star symbols and half-stars to convert to numeric scale (0-5.0).
    
    Parameters:
    -----------
    rating_str : str or NaN
        Rating string containing special characters
    
    Returns:
    --------
    float : Numeric rating (0-5.0) or np.nan if invalid
    """
    if pd.isna(rating_str) or rating_str == '':
        return np.nan
    
    # Convert to string
    rating_str = str(rating_str)
    
    # Common star symbols that might appear (due to encoding issues)
    # These are Unicode characters that represent stars
    star_patterns = [
        '\u2605',  # ★ (black star)
        '\u2606',  # ☆ (white star)
        '\u272F',  # ✯ (pinwheel star)
        '\u2730',  # ✰ (shadowed white star)
        '★',      # Black star (if properly encoded)
        '☆',      # White star (if properly encoded)
    ]
    
    # Half-star patterns
    half_star_patterns = [
        '\u00BD',  # ½ (vulgar fraction one half)
        '\u00BE',  # ¾ (vulgar fraction three quarters)
        '½',       # Half symbol
        'Ā½',      # As mentioned in description
    ]
    
    # Count full stars
    full_stars = 0
    for pattern in star_patterns:
        count = rating_str.count(pattern)
        full_stars += count
    
    # Handle corrupted star patterns (common encoding issue)
    # The pattern '??' (3 characters) represents one star
    # Also check for 'ā??' as mentioned in the description
    corrupted_star_patterns = ['??', 'ā??']
    for pattern in corrupted_star_patterns:
        if pattern in rating_str:
            # Count occurrences - each pattern represents one star
            full_stars += rating_str.count(pattern)
    
    # Also try to detect corrupted stars by looking for repeated non-ASCII 3-char sequences
    # This handles cases where the exact pattern isn't matched
    if full_stars == 0:
        # Look for patterns of 3 non-ASCII characters that might be corrupted stars
        corrupted_sequences = re.findall(r'[^\x00-\x7F]{3}', rating_str)
        if len(corrupted_sequences) > 0:
            # Each 3-character sequence likely represents one star
            # But be conservative - only if we see reasonable patterns
            unique_sequences = len(set(corrupted_sequences))
            if unique_sequences <= 2:  # Likely all the same corrupted star pattern
                full_stars = len(corrupted_sequences)
    
    # Count half stars
    half_stars = 0
    for pattern in half_star_patterns:
        count = rating_str.count(pattern)
        half_stars += count
    
    # Check for 'Ā½' specifically
    if 'Ā½' in rating_str:
        half_stars += rating_str.count('Ā½')
    
    # Also try to detect half-stars in corrupted form
    # Look for patterns that might be half-star
    if '½' in rating_str or '\u00BD' in rating_str:
        # Count any half symbols
        half_stars += rating_str.count('½') + rating_str.count('\u00BD')
    
    # Calculate total rating
    total_rating = full_stars + (half_stars * 0.5)
    
    # Validate range (Letterboxd uses 0-5 stars)
    if total_rating > 5.0:
        total_rating = 5.0
    
    # Return NaN if no valid rating found
    # But be more lenient - if we have any non-empty string, try to extract something
    if total_rating == 0:
        # Last resort: try to find numeric patterns
        numeric_match = re.search(r'(\d+\.?\d*)', rating_str)
        if numeric_match:
            val = float(numeric_match.group(1))
            if 0 <= val <= 5:
                return val
        return np.nan
    
    return total_rating


def clean_data(letterboxd_df, metacritic_df):
    """
    Clean text columns, handle missing values, and prepare data for graph construction.
    
    Parameters:
    -----------
    letterboxd_df : pd.DataFrame
        Raw Letterboxd data
    metacritic_df : pd.DataFrame
        Raw Metacritic data
    
    Returns:
    --------
    tuple : (cleaned_letterboxd_df, cleaned_metacritic_df)
    """
    print("\nCleaning data...")
    
    # Clean Letterboxd data
    letterboxd_clean = letterboxd_df.copy()
    
    # Strip whitespace from text columns
    if 'Reviewer name' in letterboxd_clean.columns:
        letterboxd_clean['Reviewer name'] = letterboxd_clean['Reviewer name'].astype(str).str.strip()
    if 'Movie name' in letterboxd_clean.columns:
        letterboxd_clean['Movie name'] = letterboxd_clean['Movie name'].astype(str).str.strip()
    
    # Parse ratings
    print("  Parsing ratings...")
    letterboxd_clean['Rating_numeric'] = letterboxd_clean['Rating'].apply(parse_rating)
    
    # Clean numeric columns
    if 'Like count' in letterboxd_clean.columns:
        letterboxd_clean['Like count'] = letterboxd_clean['Like count'].astype(str).str.replace(',', '').str.replace('likes', '').str.strip()
        letterboxd_clean['Like count'] = pd.to_numeric(letterboxd_clean['Like count'], errors='coerce').fillna(0)
    
    if 'Comment count' in letterboxd_clean.columns:
        letterboxd_clean['Comment count'] = letterboxd_clean['Comment count'].astype(str).str.replace('K', '000').str.replace(',', '').str.strip()
        letterboxd_clean['Comment count'] = pd.to_numeric(letterboxd_clean['Comment count'], errors='coerce').fillna(0)
    
    # Remove rows with missing essential data
    initial_count = len(letterboxd_clean)
    letterboxd_clean = letterboxd_clean.dropna(subset=['Reviewer name', 'Movie name'])
    letterboxd_clean = letterboxd_clean[letterboxd_clean['Reviewer name'] != '']
    letterboxd_clean = letterboxd_clean[letterboxd_clean['Movie name'] != '']
    removed = initial_count - len(letterboxd_clean)
    if removed > 0:
        print(f"  Removed {removed} rows with missing reviewer or movie names")
    
    # Clean Metacritic data
    metacritic_clean = metacritic_df.copy()
    
    if 'Movie name' in metacritic_clean.columns:
        metacritic_clean['Movie name'] = metacritic_clean['Movie name'].astype(str).str.strip()
    
    # Clean user rating (convert to 0-5 scale if needed)
    if 'User rating' in metacritic_clean.columns:
        metacritic_clean['User rating'] = pd.to_numeric(metacritic_clean['User rating'], errors='coerce')
        # Convert from 0-10 scale to 0-5 scale if needed
        if metacritic_clean['User rating'].max() > 5:
            metacritic_clean['User rating_5scale'] = metacritic_clean['User rating'] / 2.0
        else:
            metacritic_clean['User rating_5scale'] = metacritic_clean['User rating']
    
    print(f"✓ Data cleaned: {len(letterboxd_clean)} Letterboxd reviews, {len(metacritic_clean)} Metacritic entries")
    
    return letterboxd_clean, metacritic_clean


# ============================================================================
# 2. BIPARTITE GRAPH CONSTRUCTION
# ============================================================================

def build_bipartite_graph(df):
    """
    Build a bipartite graph with reviewers and movies as node sets.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned Letterboxd dataframe
    
    Returns:
    --------
    networkx.Graph : Bipartite graph
    """
    print("\nBuilding bipartite graph...")
    
    G = nx.Graph()
    
    # Add nodes and edges
    reviewers = set()
    movies = set()
    edges_data = []
    
    for idx, row in df.iterrows():
        reviewer = str(row['Reviewer name']).strip()
        movie = str(row['Movie name']).strip()
        
        if reviewer and movie:
            reviewers.add(reviewer)
            movies.add(movie)
            
            # Prepare edge attributes
            edge_attrs = {}
            if 'Rating_numeric' in row and pd.notna(row['Rating_numeric']):
                edge_attrs['rating'] = float(row['Rating_numeric'])
            if 'Review date' in row and pd.notna(row['Review date']):
                edge_attrs['review_date'] = str(row['Review date'])
            if 'Like count' in row and pd.notna(row['Like count']):
                edge_attrs['like_count'] = float(row['Like count'])
            if 'Comment count' in row and pd.notna(row['Comment count']):
                edge_attrs['comment_count'] = float(row['Comment count'])
            
            edges_data.append((reviewer, movie, edge_attrs))
    
    # Add nodes with attributes
    for reviewer in reviewers:
        G.add_node(reviewer, bipartite=0, node_type='reviewer')
    
    for movie in movies:
        G.add_node(movie, bipartite=1, node_type='movie')
    
    # Add edges
    G.add_edges_from(edges_data)
    
    # Add node attributes
    # Calculate reviewer activity
    reviewer_activity = df.groupby('Reviewer name').size().to_dict()
    for reviewer in reviewers:
        if reviewer in reviewer_activity:
            G.nodes[reviewer]['review_count'] = reviewer_activity[reviewer]
    
    # Add movie attributes
    if 'Release Year' in df.columns:
        movie_years = df.groupby('Movie name')['Release Year'].first().to_dict()
        for movie in movies:
            if movie in movie_years and pd.notna(movie_years[movie]):
                try:
                    # Clean the year value - remove spaces and extract digits
                    year_str = str(movie_years[movie]).strip()
                    # Remove all spaces and extract only digits
                    year_digits = re.sub(r'[^\d]', '', year_str)
                    if year_digits:
                        year_int = int(year_digits)
                        # Validate year range (reasonable movie years)
                        if 1880 <= year_int <= 2030:
                            G.nodes[movie]['release_year'] = year_int
                except (ValueError, TypeError):
                    # Skip invalid years
                    pass
    
    print(f"✓ Bipartite graph created:")
    print(f"  - Reviewers: {len(reviewers)}")
    print(f"  - Movies: {len(movies)}")
    print(f"  - Edges: {G.number_of_edges()}")
    print(f"  - Density: {nx.density(G):.6f}")
    
    return G


# ============================================================================
# 3. NETWORK PROJECTIONS
# ============================================================================

def project_graph(G_bipartite, nodes_to_project, weight_method='jaccard', min_shared=1):
    """
    Create a unipartite projection from a bipartite graph.
    
    Parameters:
    -----------
    G_bipartite : networkx.Graph
        Bipartite graph
    nodes_to_project : set
        Set of nodes to project (either reviewers or movies)
    weight_method : str
        Method for edge weights: 'jaccard', 'count', or 'weighted'
    min_shared : int
        Minimum number of shared neighbors to create an edge
    
    Returns:
    --------
    networkx.Graph : Projected unipartite graph
    """
    G_projected = nx.Graph()
    
    # Get all nodes of the other type
    other_nodes = set(G_bipartite.nodes()) - nodes_to_project
    
    # Build adjacency for nodes to project
    node_neighbors = {}
    for node in nodes_to_project:
        if node in G_bipartite:
            node_neighbors[node] = set(G_bipartite.neighbors(node))
    
    # Create edges between nodes with shared neighbors
    nodes_list = list(nodes_to_project)
    for i, node1 in enumerate(nodes_list):
        if node1 not in node_neighbors:
            continue
        
        neighbors1 = node_neighbors[node1]
        
        for node2 in nodes_list[i+1:]:
            if node2 not in node_neighbors:
                continue
            
            neighbors2 = node_neighbors[node2]
            shared = neighbors1 & neighbors2
            
            if len(shared) >= min_shared:
                if weight_method == 'jaccard':
                    union = neighbors1 | neighbors2
                    weight = len(shared) / len(union) if len(union) > 0 else 0
                elif weight_method == 'count':
                    weight = len(shared)
                elif weight_method == 'weighted':
                    # Weight by average rating similarity
                    shared_ratings1 = []
                    shared_ratings2 = []
                    for shared_node in shared:
                        if 'rating' in G_bipartite[node1][shared_node]:
                            shared_ratings1.append(G_bipartite[node1][shared_node]['rating'])
                        if 'rating' in G_bipartite[node2][shared_node]:
                            shared_ratings2.append(G_bipartite[node2][shared_node]['rating'])
                    
                    if shared_ratings1 and shared_ratings2:
                        avg_rating1 = np.mean(shared_ratings1)
                        avg_rating2 = np.mean(shared_ratings2)
                        rating_sim = 1 - abs(avg_rating1 - avg_rating2) / 5.0
                        weight = len(shared) * rating_sim
                    else:
                        weight = len(shared)
                else:
                    weight = len(shared)
                
                G_projected.add_edge(node1, node2, weight=weight, shared_count=len(shared))
    
    return G_projected


def create_projections(G_bipartite, min_shared_reviews=2, min_shared_movies=2):
    """
    Create both user-user and movie-movie projections.
    
    Parameters:
    -----------
    G_bipartite : networkx.Graph
        Bipartite graph
    min_shared_reviews : int
        Minimum shared movies for user-user edges
    min_shared_movies : int
        Minimum shared reviewers for movie-movie edges
    
    Returns:
    --------
    tuple : (user_user_graph, movie_movie_graph)
    """
    print("\nCreating network projections...")
    
    # Get node sets
    reviewers = {n for n, d in G_bipartite.nodes(data=True) if d.get('bipartite') == 0}
    movies = {n for n, d in G_bipartite.nodes(data=True) if d.get('bipartite') == 1}
    
    # User-User projection
    print("  Creating user-user projection...")
    G_user = project_graph(G_bipartite, reviewers, weight_method='jaccard', min_shared=min_shared_reviews)
    print(f"    ✓ User-user graph: {G_user.number_of_nodes()} nodes, {G_user.number_of_edges()} edges")
    
    # Movie-Movie projection
    print("  Creating movie-movie projection...")
    G_movie = project_graph(G_bipartite, movies, weight_method='jaccard', min_shared=min_shared_movies)
    print(f"    ✓ Movie-movie graph: {G_movie.number_of_nodes()} nodes, {G_movie.number_of_edges()} edges")
    
    return G_user, G_movie


# ============================================================================
# 4. CENTRALITY ANALYSIS
# ============================================================================

def calculate_centralities(G):
    """
    Calculate all centrality measures for a graph.
    
    Parameters:
    -----------
    G : networkx.Graph
        Graph to analyze
    
    Returns:
    --------
    pd.DataFrame : Centrality measures for each node
    """
    print("  Calculating centrality measures...")
    
    centralities = {}
    
    # Degree centrality
    centralities['degree'] = nx.degree_centrality(G)
    
    # Betweenness centrality (sample for large graphs)
    if G.number_of_nodes() > 1000:
        print("    Computing betweenness centrality (sampled for large graph)...")
        centralities['betweenness'] = nx.betweenness_centrality(G, k=min(100, G.number_of_nodes()))
    else:
        centralities['betweenness'] = nx.betweenness_centrality(G)
    
    # Closeness centrality
    if nx.is_connected(G):
        centralities['closeness'] = nx.closeness_centrality(G)
    else:
        # For disconnected graphs, compute for each component
        centralities['closeness'] = {}
        for component in nx.connected_components(G):
            subgraph = G.subgraph(component)
            closeness_sub = nx.closeness_centrality(subgraph)
            centralities['closeness'].update(closeness_sub)
    
    # Eigenvector centrality
    try:
        centralities['eigenvector'] = nx.eigenvector_centrality(G, max_iter=1000)
    except:
        centralities['eigenvector'] = {n: 0 for n in G.nodes()}
    
    # PageRank
    centralities['pagerank'] = nx.pagerank(G)
    
    # Create DataFrame
    df_centrality = pd.DataFrame(centralities)
    df_centrality.index.name = 'node'
    df_centrality = df_centrality.reset_index()
    
    return df_centrality


def analyze_centralities(G_user, G_movie):
    """
    Analyze centralities for both projections.
    
    Parameters:
    -----------
    G_user : networkx.Graph
        User-user projection
    G_movie : networkx.Graph
        Movie-movie projection
    
    Returns:
    --------
    tuple : (user_centralities_df, movie_centralities_df)
    """
    print("\nAnalyzing centralities...")
    
    print("  User-user graph:")
    user_centralities = calculate_centralities(G_user)
    
    print("  Movie-movie graph:")
    movie_centralities = calculate_centralities(G_movie)
    
    return user_centralities, movie_centralities


# ============================================================================
# 5. COMMUNITY DETECTION
# ============================================================================

def detect_communities(G, method='louvain'):
    """
    Apply community detection algorithm.
    
    Parameters:
    -----------
    G : networkx.Graph
        Graph to analyze
    method : str
        Method: 'louvain', 'leiden', or 'label_propagation'
    
    Returns:
    --------
    dict : Node to community ID mapping
    """
    if method == 'louvain':
        if not LOUVAIN_AVAILABLE:
            print(f"    Warning: Louvain not available, using label propagation instead")
            method = 'label_propagation'
        else:
            communities = community_louvain.best_partition(G)
            return communities
    
    if method == 'leiden':
        if not LEIDEN_AVAILABLE:
            print(f"    Warning: Leiden not available, using label propagation instead")
            method = 'label_propagation'
        else:
            try:
                communities_dict = algorithms.leiden(G)
                # Convert to node->community_id format
                communities = {}
                for i, community in enumerate(communities_dict.communities):
                    for node in community:
                        communities[node] = i
                return communities
            except:
                method = 'label_propagation'
    
    if method == 'label_propagation':
        communities_dict = nx.community.label_propagation_communities(G)
        communities = {}
        for i, community in enumerate(communities_dict):
            for node in community:
                communities[node] = i
        return communities
    
    return {n: 0 for n in G.nodes()}


def analyze_communities(G_user, G_movie):
    """
    Apply community detection to both projections.
    
    Parameters:
    -----------
    G_user : networkx.Graph
        User-user projection
    G_movie : networkx.Graph
        Movie-movie projection
    
    Returns:
    --------
    tuple : (user_communities, movie_communities, user_modularity, movie_modularity)
    """
    print("\nDetecting communities...")
    
    # User communities
    print("  User-user graph:")
    user_communities = detect_communities(G_user, method='louvain')
    if LOUVAIN_AVAILABLE:
        user_modularity = community_louvain.modularity(user_communities, G_user)
        print(f"    ✓ Modularity: {user_modularity:.4f}")
    else:
        user_modularity = None
    
    # Movie communities
    print("  Movie-movie graph:")
    movie_communities = detect_communities(G_movie, method='louvain')
    if LOUVAIN_AVAILABLE:
        movie_modularity = community_louvain.modularity(movie_communities, G_movie)
        print(f"    ✓ Modularity: {movie_modularity:.4f}")
    else:
        movie_modularity = None
    
    return user_communities, movie_communities, user_modularity, movie_modularity


# ============================================================================
# 6. RECOMMENDATION SYSTEM
# ============================================================================

def recommend_movies_for_user(user, G_user, G_bipartite, top_n=10, min_rating=3.0):
    """
    Recommend movies for a given user using graph-based approach.
    
    Parameters:
    -----------
    user : str
        Reviewer name
    G_user : networkx.Graph
        User-user projection
    G_bipartite : networkx.Graph
        Bipartite graph
    top_n : int
        Number of recommendations
    min_rating : float
        Minimum rating threshold for recommendations
    
    Returns:
    --------
    list : List of (movie, score) tuples
    """
    if user not in G_user:
        return []
    
    # Get similar users
    similar_users = list(G_user.neighbors(user))
    
    # Get movies already reviewed by user
    user_movies = set(G_bipartite.neighbors(user))
    
    # Collect candidate movies from similar users
    movie_scores = defaultdict(lambda: {'score': 0, 'count': 0, 'ratings': []})
    
    for similar_user in similar_users:
        similarity = G_user[user][similar_user].get('weight', 1.0)
        
        # Get movies reviewed by similar user
        for movie in G_bipartite.neighbors(similar_user):
            if movie not in user_movies:
                # Get rating
                rating = G_bipartite[similar_user][movie].get('rating', 0)
                if rating >= min_rating:
                    movie_scores[movie]['score'] += similarity * rating
                    movie_scores[movie]['count'] += 1
                    movie_scores[movie]['ratings'].append(rating)
    
    # Calculate final scores (average weighted by similarity)
    recommendations = []
    for movie, data in movie_scores.items():
        if data['count'] > 0:
            avg_score = data['score'] / data['count']
            recommendations.append((movie, avg_score))
    
    # Sort by score and return top N
    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:top_n]


def recommend_users_for_movie(movie, G_movie, G_bipartite, top_n=10):
    """
    Recommend users who might like a given movie.
    
    Parameters:
    -----------
    movie : str
        Movie name
    G_movie : networkx.Graph
        Movie-movie projection
    G_bipartite : networkx.Graph
        Bipartite graph
    top_n : int
        Number of recommendations
    
    Returns:
    --------
    list : List of (user, score) tuples
    """
    if movie not in G_movie:
        return []
    
    # Get similar movies
    similar_movies = list(G_movie.neighbors(movie))
    
    # Get users who already reviewed this movie
    movie_users = set(G_bipartite.neighbors(movie))
    
    # Collect candidate users from similar movies
    user_scores = defaultdict(lambda: {'score': 0, 'count': 0})
    
    for similar_movie in similar_movies:
        similarity = G_movie[movie][similar_movie].get('weight', 1.0)
        
        # Get users who reviewed similar movie
        for user in G_bipartite.neighbors(similar_movie):
            if user not in movie_users:
                rating = G_bipartite[user][similar_movie].get('rating', 0)
                user_scores[user]['score'] += similarity * rating
                user_scores[user]['count'] += 1
    
    # Calculate final scores
    recommendations = []
    for user, data in user_scores.items():
        if data['count'] > 0:
            avg_score = data['score'] / data['count']
            recommendations.append((user, avg_score))
    
    # Sort by score and return top N
    recommendations.sort(key=lambda x: x[1], reverse=True)
    return recommendations[:top_n]


# ============================================================================
# 7. VISUALIZATION
# ============================================================================

def visualize_network(G, communities=None, title="Network", layout='spring', 
                      node_size_factor=100, figsize=(15, 10), save_path=None):
    """
    Visualize a network with optional community coloring.
    
    Parameters:
    -----------
    G : networkx.Graph
        Graph to visualize
    communities : dict, optional
        Node to community ID mapping
    title : str
        Plot title
    layout : str
        Layout algorithm: 'spring', 'circular', 'kamada_kawai'
    node_size_factor : float
        Factor to scale node sizes
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save figure
    """
    plt.figure(figsize=figsize)
    
    # Choose layout
    if layout == 'spring':
        pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    elif layout == 'circular':
        pos = nx.circular_layout(G)
    elif layout == 'kamada_kawai':
        pos = nx.kamada_kawai_layout(G)
    else:
        pos = nx.spring_layout(G, seed=42)
    
    # Color nodes by community if provided
    if communities:
        node_colors = [communities.get(node, 0) for node in G.nodes()]
        cmap = plt.cm.tab20
    else:
        node_colors = 'lightblue'
        cmap = None
    
    # Node sizes based on degree
    node_sizes = [G.degree(node) * node_size_factor for node in G.nodes()]
    
    # Draw network
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes,
                          alpha=0.7, cmap=cmap)
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=0.5)
    
    # Add labels for high-degree nodes only (to avoid clutter)
    high_degree_nodes = [n for n in G.nodes() if G.degree(n) > np.percentile([G.degree(n) for n in G.nodes()], 90)]
    
    # Fix encoding issues and filter out problematic labels
    def fix_encoding(text):
        """Fix encoding issues in text labels - robust approach with fallback."""
        if text is None:
            return None
        
        # Convert to string if needed
        if isinstance(text, bytes):
            try:
                text = text.decode('utf-8', errors='ignore')
            except:
                try:
                    text = text.decode('latin-1', errors='ignore')
                except:
                    text = str(text, errors='ignore')
        
        text = str(text)
        original_text = text
        
        # Check for encoding issues (mojibake characters)
        problematic_chars = ['Ã', 'Â', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë', 'Ì', 'Í', 'Î', 'Ï', 'Ð', 'Ñ', 'Ò', 'Ó', 'Ô', 'Õ', 'Ö']
        has_issues = any(char in text for char in problematic_chars)
        
        if has_issues:
            # Try multiple encoding fixes
            fixed = False
            for encoding_pair in [('latin-1', 'utf-8'), ('cp1252', 'utf-8'), ('iso-8859-1', 'utf-8')]:
                try:
                    text_bytes = text.encode(encoding_pair[0], errors='ignore')
                    text = text_bytes.decode(encoding_pair[1], errors='ignore')
                    # Check if fix worked
                    if not any(char in text for char in problematic_chars):
                        fixed = True
                        break
                except:
                    continue
            
            # If still has issues after all attempts, reject this label
            if not fixed or any(char in text for char in problematic_chars):
                return None
        
        # Clean up but keep common punctuation and accented characters
        # Keep Latin extended characters (á, é, í, ó, ú, ñ, ç, etc.)
        text = re.sub(r'[^\w\s\-\(\)\[\]\.\,\'\"\:\;\!\?\/\&\u00C0-\u017F]', '', text)
        text = text.strip()
        
        # If text is too short or still has encoding issues, reject it
        if len(text) < 2:
            return None
        
        # Final check - if still has problematic chars, reject
        if any(char in text for char in problematic_chars):
            return None
        
        return text[:30] + '...' if len(text) > 30 else text
    
    # Filter labels - only keep those with valid encoding
    labels_fixed = {}
    for node in high_degree_nodes:
        fixed = fix_encoding(node)
        if fixed and fixed != "" and fixed != "None":
            labels_fixed[node] = fixed
    
    # If we don't have enough labels, try more nodes (but skip problematic ones)
    if len(labels_fixed) < 5:
        # Get more nodes and try to find valid ones
        all_nodes_sorted = sorted([(n, G.degree(n)) for n in G.nodes()], key=lambda x: x[1], reverse=True)
        for node, _ in all_nodes_sorted:
            if len(labels_fixed) >= 20:  # Limit to 20 labels max
                break
            if node not in labels_fixed:
                fixed = fix_encoding(node)
                if fixed and fixed != "" and fixed != "None":
                    labels_fixed[node] = fixed
    
    if labels_fixed:
        nx.draw_networkx_labels(G, pos, labels_fixed, font_size=12, font_weight='bold', 
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7, edgecolor='none'))
    
    plt.title(title, fontsize=20, fontweight='bold', pad=15)
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


def plot_degree_distribution(G, title="Degree Distribution", log_log=True, save_path=None):
    """Plot degree distribution."""
    degrees = [G.degree(n) for n in G.nodes()]
    
    plt.figure(figsize=(12, 8))
    
    if log_log:
        plt.loglog(sorted(degrees, reverse=True), 'b-', marker='o', markersize=6, linewidth=2)
        plt.xlabel('Rank', fontsize=16, fontweight='bold')
        plt.ylabel('Degree', fontsize=16, fontweight='bold')
        plt.title(f'{title} (Log-Log Scale)', fontsize=18, fontweight='bold', pad=15)
        plt.tick_params(axis='both', which='major', labelsize=14)
    else:
        plt.hist(degrees, bins=50, edgecolor='black', alpha=0.7)
        plt.xlabel('Degree', fontsize=16, fontweight='bold')
        plt.ylabel('Frequency', fontsize=16, fontweight='bold')
        plt.title(title, fontsize=18, fontweight='bold', pad=15)
        plt.tick_params(axis='both', which='major', labelsize=14)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


def plot_centrality_comparison(df_centrality, top_n=20, save_path=None):
    """Plot top nodes by different centrality measures."""
    fig, axes = plt.subplots(2, 3, figsize=(22, 14))
    axes = axes.flatten()
    
    centrality_types = ['degree', 'betweenness', 'closeness', 'eigenvector', 'pagerank']
    
    for idx, cent_type in enumerate(centrality_types):
        if cent_type in df_centrality.columns:
            # Get more nodes than needed, so we can filter out problematic ones
            top_nodes_all = df_centrality.nlargest(top_n * 2, cent_type)
            
            # Fix encoding and filter out problematic nodes
            def fix_encoding_for_label(text):
                """Fix encoding issues in text labels - more robust."""
                if text is None:
                    return None
                
                if isinstance(text, bytes):
                    try:
                        text = text.decode('utf-8', errors='ignore')
                    except:
                        try:
                            text = text.decode('latin-1', errors='ignore')
                        except:
                            text = str(text, errors='ignore')
                
                text = str(text)
                original_text = text
                
                # Check for encoding issues
                problematic_chars = ['Ã', 'Â', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë', 'Ì', 'Í', 'Î', 'Ï']
                has_issues = any(char in text for char in problematic_chars)
                
                if has_issues:
                    # Try multiple encoding fixes
                    fixed = False
                    for encoding_pair in [('latin-1', 'utf-8'), ('cp1252', 'utf-8'), ('iso-8859-1', 'utf-8')]:
                        try:
                            text_bytes = text.encode(encoding_pair[0], errors='ignore')
                            text = text_bytes.decode(encoding_pair[1], errors='ignore')
                            # Check if fix worked
                            if not any(char in text for char in problematic_chars):
                                fixed = True
                                break
                        except:
                            continue
                    
                    # If still has issues, try removing problematic chars
                    if not fixed:
                        text = re.sub(r'[ÃÂÄÅÆÇÈÉÊËÌÍÎÏ]', '', text)
                
                # Clean up but keep common punctuation
                text = re.sub(r'[^\w\s\-\(\)\[\]\.\,\'\"\:\;\!\?\/\&]', '', text)
                text = text.strip()
                
                # If text is too short or still has encoding issues, reject it
                if len(text) < 2 or any(char in text for char in problematic_chars):
                    return None
                
                return text[:25] + '...' if len(text) > 25 else text
            
            # Filter nodes - only keep those with valid encoding
            valid_nodes = []
            valid_values = []
            valid_labels = []
            
            for _, row in top_nodes_all.iterrows():
                name = row['node']
                value = row[cent_type]
                fixed_label = fix_encoding_for_label(name)
                
                if fixed_label and fixed_label != "":
                    valid_nodes.append(name)
                    valid_values.append(value)
                    valid_labels.append(fixed_label)
                    
                    # Stop when we have enough valid nodes
                    if len(valid_nodes) >= top_n:
                        break
            
            # If we don't have enough valid nodes, pad with what we have
            if len(valid_nodes) < top_n:
                print(f"    Warning: Only {len(valid_nodes)} nodes with valid encoding found for {cent_type}")
            
            # Plot only valid nodes
            if valid_nodes:
                axes[idx].barh(range(len(valid_nodes)), valid_values, height=0.8)
                axes[idx].set_yticks(range(len(valid_nodes)))
                axes[idx].set_yticklabels(valid_labels, fontsize=11)
            else:
                axes[idx].text(0.5, 0.5, f'No valid labels for {cent_type}', 
                              ha='center', va='center', transform=axes[idx].transAxes, fontsize=12)
            axes[idx].set_xlabel(cent_type.capitalize(), fontsize=14, fontweight='bold')
            axes[idx].set_title(f'Top {top_n} by {cent_type.capitalize()}', fontsize=16, fontweight='bold', pad=10)
            axes[idx].invert_yaxis()
            axes[idx].grid(True, alpha=0.3, axis='x')
            axes[idx].tick_params(axis='x', labelsize=12)
    
    # Remove empty subplot
    axes[5].axis('off')
    
    plt.tight_layout(pad=3.0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


def plot_community_statistics(communities, title="Community Statistics", save_path=None):
    """Plot community size distribution."""
    community_sizes = Counter(communities.values())
    sizes = sorted(community_sizes.values(), reverse=True)
    
    plt.figure(figsize=(12, 8))
    plt.bar(range(len(sizes)), sizes, edgecolor='black', alpha=0.7, width=0.8)
    plt.xlabel('Community Rank', fontsize=16, fontweight='bold')
    plt.ylabel('Community Size', fontsize=16, fontweight='bold')
    plt.title(title, fontsize=18, fontweight='bold', pad=15)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


def plot_rating_comparison(letterboxd_df, metacritic_df, save_path=None):
    """Compare rating distributions between Letterboxd and Metacritic."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Letterboxd ratings
    if 'Rating_numeric' in letterboxd_df.columns:
        letterboxd_ratings = letterboxd_df['Rating_numeric'].dropna()
        axes[0].hist(letterboxd_ratings, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
        axes[0].set_xlabel('Rating (0-5 scale)', fontsize=16, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=16, fontweight='bold')
        axes[0].set_title('Letterboxd Rating Distribution', fontsize=18, fontweight='bold', pad=15)
        axes[0].tick_params(axis='both', which='major', labelsize=14)
        axes[0].grid(True, alpha=0.3, axis='y')
    
    # Metacritic ratings
    if 'User rating_5scale' in metacritic_df.columns:
        metacritic_ratings = metacritic_df['User rating_5scale'].dropna()
        axes[1].hist(metacritic_ratings, bins=20, edgecolor='black', alpha=0.7, color='coral')
        axes[1].set_xlabel('Rating (0-5 scale)', fontsize=16, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=16, fontweight='bold')
        axes[1].set_title('Metacritic User Rating Distribution', fontsize=18, fontweight='bold', pad=15)
        axes[1].tick_params(axis='both', which='major', labelsize=14)
        axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(pad=3.0)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


def visualize_top10_bipartite_subgraph(G_bipartite, save_path=None, figsize=(18, 12), node_size_factor=200):
    """
    Visualize top 10% of nodes by degree centrality in bipartite graph.
    
    This function filters the bipartite graph to show only the most active nodes,
    avoiding the "hairball" visualization problem of showing the entire network.
    
    Parameters:
    -----------
    G_bipartite : networkx.Graph
        Bipartite graph with reviewers and movies
    save_path : str, optional
        Path to save the figure
    figsize : tuple
        Figure size (width, height)
    node_size_factor : float
        Factor to scale node sizes based on degree
    
    Returns:
    --------
    None
    """
    print("  Creating top 10% bipartite subgraph visualization...")
    
    # Calculate degree centrality for all nodes
    degree_centrality = nx.degree_centrality(G_bipartite)
    
    # Sort nodes by degree centrality and get top 10%
    sorted_nodes = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)
    num_top_nodes = max(1, int(len(sorted_nodes) * 0.10))  # Top 10%, at least 1 node
    top_nodes = [node for node, _ in sorted_nodes[:num_top_nodes]]
    
    print(f"    Selected {len(top_nodes)} nodes (top 10%) from {len(G_bipartite.nodes())} total nodes")
    
    # Create subgraph with only top 10% nodes and edges between them
    G_subgraph = G_bipartite.subgraph(top_nodes)
    
    if G_subgraph.number_of_nodes() == 0:
        print("    Warning: Subgraph is empty, skipping visualization")
        return None
    
    print(f"    Subgraph contains {G_subgraph.number_of_nodes()} nodes and {G_subgraph.number_of_edges()} edges")
    
    # Create figure
    plt.figure(figsize=figsize)
    
    # Use spring layout with fixed seed for reproducibility
    pos = nx.spring_layout(G_subgraph, k=1, iterations=50, seed=42)
    
    # Separate nodes by type (reviewers vs movies)
    reviewers = [n for n, d in G_subgraph.nodes(data=True) if d.get('bipartite') == 0]
    movies = [n for n, d in G_subgraph.nodes(data=True) if d.get('bipartite') == 1]
    
    # Color coding: Movies = Orange, Reviewers = Blue
    node_colors = []
    for node in G_subgraph.nodes():
        if node in movies:
            node_colors.append('orange')  # Movies = Orange
        else:
            node_colors.append('blue')    # Reviewers = Blue
    
    # Node sizing based on degree (larger nodes = more connections)
    node_sizes = [G_subgraph.degree(node) * node_size_factor for node in G_subgraph.nodes()]
    
    # Draw edges first (so nodes appear on top)
    nx.draw_networkx_edges(G_subgraph, pos, alpha=0.3, width=0.5, edge_color='gray')
    
    # Draw nodes with colors and sizes
    nx.draw_networkx_nodes(G_subgraph, pos, node_color=node_colors, 
                          node_size=node_sizes, alpha=0.8)
    
    # Calculate degree centrality for nodes in subgraph to find top 20 most central
    subgraph_degree_centrality = nx.degree_centrality(G_subgraph)
    sorted_subgraph_nodes = sorted(subgraph_degree_centrality.items(), 
                                   key=lambda x: x[1], reverse=True)
    top_20_nodes = [node for node, _ in sorted_subgraph_nodes[:20]]
    
    # Add labels only for top 20 most central nodes in subgraph
    # Fix encoding and truncate long labels - skip problematic ones
    def fix_encoding_for_label(text):
        """Fix encoding issues in text labels - more robust."""
        if text is None:
            return None
        
        if isinstance(text, bytes):
            try:
                text = text.decode('utf-8', errors='ignore')
            except:
                try:
                    text = text.decode('latin-1', errors='ignore')
                except:
                    text = str(text, errors='ignore')
        
        text = str(text)
        
        # Check for encoding issues
        has_issues = any(char in text for char in ['Ã', 'Â', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë'])
        
        if has_issues:
            try:
                text_bytes = text.encode('latin-1', errors='ignore')
                text = text_bytes.decode('utf-8', errors='ignore')
            except:
                try:
                    text_bytes = text.encode('cp1252', errors='ignore')
                    text = text_bytes.decode('utf-8', errors='ignore')
                except:
                    text = re.sub(r'[ÃÂÄÅÆÇÈÉÊË]', '', text)
        
        # Clean up but keep common punctuation
        text = re.sub(r'[^\w\s\-\(\)\[\]\.\,\'\"\:\;\!\?\/\&]', '', text)
        text = text.strip()
        
        if len(text) < 2:
            return None
        
        return text[:25] + '...' if len(text) > 25 else text
    
    # Filter nodes - only label those with valid encoding
    labels = {}
    for node in top_20_nodes:
        fixed = fix_encoding_for_label(node)
        if fixed and fixed != "" and fixed != "None":
            # Double check - if it still has encoding issues, skip it
            if not any(char in fixed for char in ['Ã', 'Â', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë']):
                labels[node] = fixed
    
    # If we don't have enough labels, expand the search to more nodes
    if len(labels) < 10:
        # Try more nodes until we get at least 10 good labels
        for node in sorted(subgraph_degree_centrality.items(), key=lambda x: x[1], reverse=True)[20:50]:
            if len(labels) >= 15:
                break
            fixed = fix_encoding_for_label(node[0])
            if fixed and fixed != "" and fixed != "None":
                if not any(char in fixed for char in ['Ã', 'Â', 'Ä', 'Å', 'Æ', 'Ç', 'È', 'É', 'Ê', 'Ë']):
                    labels[node[0]] = fixed
    
    if labels:
        nx.draw_networkx_labels(G_subgraph, pos, labels, font_size=11, 
                               font_weight='bold', alpha=0.95,
                               bbox=dict(boxstyle='round,pad=0.4', facecolor='white', 
                                       alpha=0.85, edgecolor='black', linewidth=0.5))
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', alpha=0.8, label='Reviewers'),
        Patch(facecolor='orange', alpha=0.8, label='Movies')
    ]
    plt.legend(handles=legend_elements, loc='upper right', fontsize=14, framealpha=0.9)
    
    # Set title
    plt.title("Network Visualization of Top 10% Most Active Reviewers and Movies", 
             fontsize=20, fontweight='bold', pad=20)
    
    plt.axis('off')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"    Saved: {save_path}")
    
    plt.close()  # Close figure to free memory
    return None


# ============================================================================
# 8. REPORTING
# ============================================================================

def generate_report(G_bipartite, G_user, G_movie, user_centralities, movie_centralities,
                   user_communities, movie_communities, letterboxd_df, save_path=None):
    """
    Generate comprehensive analysis report.
    
    Parameters:
    -----------
    G_bipartite : networkx.Graph
        Bipartite graph
    G_user : networkx.Graph
        User-user projection
    G_movie : networkx.Graph
        Movie-movie projection
    user_centralities : pd.DataFrame
        User centrality measures
    movie_centralities : pd.DataFrame
        Movie centrality measures
    user_communities : dict
        User community assignments
    movie_communities : dict
        Movie community assignments
    letterboxd_df : pd.DataFrame
        Cleaned Letterboxd data
    save_path : str, optional
        Path to save report
    """
    report = []
    report.append("=" * 80)
    report.append("MOVIE REVIEW SOCIAL NETWORK ANALYSIS REPORT")
    report.append("=" * 80)
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Bipartite Graph Statistics
    report.append("BIPARTITE GRAPH STATISTICS")
    report.append("-" * 80)
    report.append(f"Total Nodes: {G_bipartite.number_of_nodes()}")
    report.append(f"Total Edges: {G_bipartite.number_of_edges()}")
    report.append(f"Density: {nx.density(G_bipartite):.6f}")
    report.append(f"Number of Components: {nx.number_connected_components(G_bipartite)}")
    report.append("")
    
    # User-User Projection Statistics
    report.append("USER-USER PROJECTION STATISTICS")
    report.append("-" * 80)
    report.append(f"Nodes (Users): {G_user.number_of_nodes()}")
    report.append(f"Edges: {G_user.number_of_edges()}")
    report.append(f"Density: {nx.density(G_user):.6f}")
    if nx.is_connected(G_user):
        report.append(f"Average Path Length: {nx.average_shortest_path_length(G_user):.4f}")
        report.append(f"Diameter: {nx.diameter(G_user)}")
    report.append(f"Clustering Coefficient: {nx.average_clustering(G_user):.4f}")
    report.append("")
    
    # Top Influential Reviewers
    report.append("TOP 10 INFLUENTIAL REVIEWERS (by PageRank)")
    report.append("-" * 80)
    top_reviewers = user_centralities.nlargest(10, 'pagerank')
    for idx, row in top_reviewers.iterrows():
        report.append(f"{idx+1:2d}. {row['node']:30s} (PageRank: {row['pagerank']:.6f})")
    report.append("")
    
    # Movie-Movie Projection Statistics
    report.append("MOVIE-MOVIE PROJECTION STATISTICS")
    report.append("-" * 80)
    report.append(f"Nodes (Movies): {G_movie.number_of_nodes()}")
    report.append(f"Edges: {G_movie.number_of_edges()}")
    report.append(f"Density: {nx.density(G_movie):.6f}")
    if nx.is_connected(G_movie):
        report.append(f"Average Path Length: {nx.average_shortest_path_length(G_movie):.4f}")
        report.append(f"Diameter: {nx.diameter(G_movie)}")
    report.append(f"Clustering Coefficient: {nx.average_clustering(G_movie):.4f}")
    report.append("")
    
    # Top Popular Movies
    report.append("TOP 10 POPULAR MOVIES (by PageRank)")
    report.append("-" * 80)
    top_movies = movie_centralities.nlargest(10, 'pagerank')
    for idx, row in top_movies.iterrows():
        report.append(f"{idx+1:2d}. {row['node']:50s} (PageRank: {row['pagerank']:.6f})")
    report.append("")
    
    # Community Statistics
    report.append("COMMUNITY DETECTION RESULTS")
    report.append("-" * 80)
    user_comm_sizes = Counter(user_communities.values())
    movie_comm_sizes = Counter(movie_communities.values())
    report.append(f"User Communities: {len(user_comm_sizes)}")
    report.append(f"  Largest community: {max(user_comm_sizes.values())} users")
    report.append(f"  Average community size: {np.mean(list(user_comm_sizes.values())):.2f}")
    report.append(f"Movie Communities: {len(movie_comm_sizes)}")
    report.append(f"  Largest community: {max(movie_comm_sizes.values())} movies")
    report.append(f"  Average community size: {np.mean(list(movie_comm_sizes.values())):.2f}")
    report.append("")
    
    # Rating Statistics
    report.append("RATING STATISTICS")
    report.append("-" * 80)
    if 'Rating_numeric' in letterboxd_df.columns:
        ratings = letterboxd_df['Rating_numeric'].dropna()
        report.append(f"Total Ratings: {len(ratings)}")
        report.append(f"Average Rating: {ratings.mean():.2f}")
        report.append(f"Median Rating: {ratings.median():.2f}")
        report.append(f"Rating Range: {ratings.min():.1f} - {ratings.max():.1f}")
    report.append("")
    
    report.append("=" * 80)
    
    report_text = "\n".join(report)
    
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"  Saved report: {save_path}")
    
    print("\n" + report_text)
    
    return report_text


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("=" * 80)
    print("MOVIE REVIEW SOCIAL NETWORK ANALYSIS PIPELINE")
    print("=" * 80)
    print()
    
    # Create output directories
    output_dirs = ['outputs', 'outputs/cleaned_data', 'outputs/graphs', 
                   'outputs/visualizations', 'outputs/reports']
    for dir_path in output_dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    # 1. Load data
    # Check if archive directory exists, create if not
    if not os.path.exists('archive'):
        os.makedirs('archive', exist_ok=True)
    
    # Try to load original files, fallback to cleaned data if original files don't exist
    letterboxd_path = 'archive/letterboxd-reviews.csv'
    metacritic_path = 'archive/metacritic-reviews.csv'
    
    # Check if original files exist, if not try cleaned data
    if not os.path.exists(letterboxd_path):
        cleaned_letterboxd = 'outputs/cleaned_data/letterboxd_cleaned.csv'
        if os.path.exists(cleaned_letterboxd):
            print("⚠ Original Letterboxd file not found, using cleaned data from previous run.")
            letterboxd_path = cleaned_letterboxd
        else:
            raise FileNotFoundError(
                f"Letterboxd file not found at: {letterboxd_path}\n"
                f"Cleaned data also not found at: {cleaned_letterboxd}\n"
                f"Please place 'letterboxd-reviews.csv' in the 'archive/' directory."
            )
    
    if not os.path.exists(metacritic_path):
        cleaned_metacritic = 'outputs/cleaned_data/metacritic_cleaned.csv'
        if os.path.exists(cleaned_metacritic):
            print("⚠ Original Metacritic file not found, using cleaned data from previous run.")
            metacritic_path = cleaned_metacritic
        else:
            raise FileNotFoundError(
                f"Metacritic file not found at: {metacritic_path}\n"
                f"Cleaned data also not found at: {cleaned_metacritic}\n"
                f"Please place 'metacritic-reviews.csv' in the 'archive/' directory."
            )
    
    letterboxd_df, metacritic_df = load_data(letterboxd_path, metacritic_path)
    
    # 2. Clean data
    letterboxd_clean, metacritic_clean = clean_data(letterboxd_df, metacritic_df)
    
    # Save cleaned data
    letterboxd_clean.to_csv('outputs/cleaned_data/letterboxd_cleaned.csv', index=False)
    metacritic_clean.to_csv('outputs/cleaned_data/metacritic_cleaned.csv', index=False)
    print("✓ Cleaned data saved")
    
    # 3. Build bipartite graph
    G_bipartite = build_bipartite_graph(letterboxd_clean)
    
    # Save graph
    nx.write_gexf(G_bipartite, 'outputs/graphs/bipartite_graph.gexf')
    print("✓ Bipartite graph saved")
    
    # 4. Create projections
    G_user, G_movie = create_projections(G_bipartite, min_shared_reviews=2, min_shared_movies=2)
    
    # Save projections
    nx.write_gexf(G_user, 'outputs/graphs/user_user_projection.gexf')
    nx.write_gexf(G_movie, 'outputs/graphs/movie_movie_projection.gexf')
    print("✓ Projections saved")
    
    # 5. Calculate centralities
    user_centralities, movie_centralities = analyze_centralities(G_user, G_movie)
    
    # Save centralities
    user_centralities.to_csv('outputs/reports/user_centralities.csv', index=False)
    movie_centralities.to_csv('outputs/reports/movie_centralities.csv', index=False)
    print("✓ Centralities saved")
    
    # 6. Community detection
    user_communities, movie_communities, user_modularity, movie_modularity = analyze_communities(G_user, G_movie)
    
    # 7. Visualizations
    print("\nGenerating visualizations...")
    
    # Delete old visualization files to ensure fresh output
    import glob
    old_viz_files = glob.glob('outputs/visualizations/*.png')
    for f in old_viz_files:
        try:
            os.remove(f)
        except:
            pass
    if old_viz_files:
        print(f"  Removed {len(old_viz_files)} old visualization files")
    
    # Network visualizations (sample for large graphs)
    if G_user.number_of_nodes() <= 500:
        visualize_network(G_user, user_communities, 
                        title="User-User Network with Communities",
                        save_path='outputs/visualizations/user_user_network.png')
    else:
        # Sample for large graphs
        sample_nodes = list(G_user.nodes())[:500]
        G_user_sample = G_user.subgraph(sample_nodes)
        user_comm_sample = {n: user_communities.get(n, 0) for n in sample_nodes}
        visualize_network(G_user_sample, user_comm_sample,
                        title="User-User Network (Sample) with Communities",
                        save_path='outputs/visualizations/user_user_network_sample.png')
    
    if G_movie.number_of_nodes() <= 500:
        visualize_network(G_movie, movie_communities,
                        title="Movie-Movie Network with Communities",
                        save_path='outputs/visualizations/movie_movie_network.png')
    else:
        sample_nodes = list(G_movie.nodes())[:500]
        G_movie_sample = G_movie.subgraph(sample_nodes)
        movie_comm_sample = {n: movie_communities.get(n, 0) for n in sample_nodes}
        visualize_network(G_movie_sample, movie_comm_sample,
                        title="Movie-Movie Network (Sample) with Communities",
                        save_path='outputs/visualizations/movie_movie_network_sample.png')
    
    # Top 10% bipartite subgraph visualization
    visualize_top10_bipartite_subgraph(G_bipartite,
                                      save_path='outputs/visualizations/top10_bipartite_subgraph.png')
    
    # Statistical plots
    plot_degree_distribution(G_user, title="User-User Degree Distribution",
                            save_path='outputs/visualizations/user_degree_distribution.png')
    plot_degree_distribution(G_movie, title="Movie-Movie Degree Distribution",
                            save_path='outputs/visualizations/movie_degree_distribution.png')
    
    plot_centrality_comparison(user_centralities, top_n=15,
                              save_path='outputs/visualizations/user_centrality_comparison.png')
    plot_centrality_comparison(movie_centralities, top_n=15,
                              save_path='outputs/visualizations/movie_centrality_comparison.png')
    
    plot_community_statistics(user_communities, title="User Community Size Distribution",
                            save_path='outputs/visualizations/user_community_sizes.png')
    plot_community_statistics(movie_communities, title="Movie Community Size Distribution",
                            save_path='outputs/visualizations/movie_community_sizes.png')
    
    plot_rating_comparison(letterboxd_clean, metacritic_clean,
                          save_path='outputs/visualizations/rating_comparison.png')
    
    print("✓ All visualizations saved")
    
    # Open visualizations folder automatically
    try:
        import subprocess
        import platform
        if platform.system() == 'Windows':
            os.startfile('outputs/visualizations')
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', 'outputs/visualizations'])
        else:  # Linux
            subprocess.run(['xdg-open', 'outputs/visualizations'])
        print("✓ Visualizations folder opened")
    except Exception as e:
        print(f"  Note: Could not open visualizations folder automatically: {e}")
        print(f"  Please open manually: {os.path.abspath('outputs/visualizations')}")
    
    # 8. Generate report
    print("\nGenerating report...")
    generate_report(G_bipartite, G_user, G_movie, user_centralities, movie_centralities,
                   user_communities, movie_communities, letterboxd_clean,
                   save_path='outputs/reports/analysis_report.txt')
    
    # 9. Example recommendations
    print("\n" + "=" * 80)
    print("EXAMPLE RECOMMENDATIONS")
    print("=" * 80)
    
    # Get a sample user
    sample_users = list(G_user.nodes())[:5]
    for user in sample_users:
        recommendations = recommend_movies_for_user(user, G_user, G_bipartite, top_n=5)
        if recommendations:
            print(f"\nRecommendations for user: {user}")
            for i, (movie, score) in enumerate(recommendations, 1):
                print(f"  {i}. {movie} (score: {score:.4f})")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)
    print("\nAll outputs saved to 'outputs/' directory")
    print("  - Cleaned data: outputs/cleaned_data/")
    print("  - Graph files: outputs/graphs/")
    print("  - Visualizations: outputs/visualizations/")
    print("  - Reports: outputs/reports/")


if __name__ == "__main__":
    main()

