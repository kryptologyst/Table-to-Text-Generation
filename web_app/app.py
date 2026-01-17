"""
Streamlit Web Interface for Table-to-Text Generation

This module provides a user-friendly web interface for the table-to-text
generation system using Streamlit.
"""

import streamlit as st
import pandas as pd
import json
from typing import Dict, List, Any
import plotly.express as px
import plotly.graph_objects as go

from table_to_text import TableToTextGenerator, TableToTextConfig
from data_utils import DatasetGenerator, DatasetManager, TableTextPair


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'generator' not in st.session_state:
        st.session_state.generator = None
    if 'sample_data' not in st.session_state:
        st.session_state.sample_data = None
    if 'generated_texts' not in st.session_state:
        st.session_state.generated_texts = []
    if 'metrics' not in st.session_state:
        st.session_state.metrics = {}


def load_model():
    """Load the table-to-text model."""
    try:
        with st.spinner("Loading model..."):
            config = TableToTextConfig(
                model_name="t5-small",
                max_length=150,
                num_return_sequences=2,
                temperature=0.8
            )
            st.session_state.generator = TableToTextGenerator(config)
        st.success("Model loaded successfully!")
        return True
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return False


def create_sample_data_interface():
    """Create interface for generating sample data."""
    st.subheader("📊 Generate Sample Data")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Sales Data", use_container_width=True):
            generator = DatasetGenerator()
            st.session_state.sample_data = generator.generate_sales_data(10)
            st.success("Generated 10 sales records!")
    
    with col2:
        if st.button("Financial Data", use_container_width=True):
            generator = DatasetGenerator()
            st.session_state.sample_data = generator.generate_financial_data(10)
            st.success("Generated 10 financial records!")
    
    with col3:
        if st.button("Sports Data", use_container_width=True):
            generator = DatasetGenerator()
            st.session_state.sample_data = generator.generate_sports_data(10)
            st.success("Generated 10 sports records!")


def display_data_table(data: List[TableTextPair]):
    """Display the generated data in a table format."""
    if not data:
        return
    
    st.subheader("📋 Generated Data")
    
    # Convert to DataFrame for display
    rows = []
    for i, pair in enumerate(data):
        row = pair.table_data.copy()
        row['text_description'] = pair.text_description
        row['data_type'] = pair.metadata.get('data_type', 'unknown')
        rows.append(row)
    
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    
    # Display statistics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Records", len(data))
    
    with col2:
        data_types = df['data_type'].value_counts()
        st.metric("Data Types", len(data_types))
    
    with col3:
        if 'sales' in df.columns:
            total_sales = df['sales'].sum()
            st.metric("Total Sales", f"{total_sales:,}")


def create_custom_data_interface():
    """Create interface for custom data input."""
    st.subheader("✏️ Custom Data Input")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV or JSON file", 
        type=['csv', 'json'],
        help="Upload your own tabular data"
    )
    
    if uploaded_file is not None:
        try:
            if uploaded_file.type == "text/csv":
                df = pd.read_csv(uploaded_file)
                st.dataframe(df.head())
                
                if st.button("Use Uploaded Data"):
                    # Convert DataFrame to TableTextPair format
                    pairs = []
                    for _, row in df.iterrows():
                        pairs.append(TableTextPair(
                            table_data=row.to_dict(),
                            text_description="",  # Will be generated
                            metadata={"data_type": "custom", "uploaded": True}
                        ))
                    st.session_state.sample_data = pairs
                    st.success("Data loaded successfully!")
            
            elif uploaded_file.type == "application/json":
                data = json.load(uploaded_file)
                st.json(data)
                
                if st.button("Use Uploaded Data"):
                    # Handle JSON data
                    if isinstance(data, list):
                        pairs = []
                        for item in data:
                            pairs.append(TableTextPair(
                                table_data=item,
                                text_description="",
                                metadata={"data_type": "custom", "uploaded": True}
                            ))
                        st.session_state.sample_data = pairs
                        st.success("Data loaded successfully!")
        
        except Exception as e:
            st.error(f"Error processing file: {e}")


def generate_text_interface():
    """Create interface for text generation."""
    st.subheader("🤖 Generate Text")
    
    if st.session_state.generator is None:
        st.warning("Please load the model first!")
        return
    
    if st.session_state.sample_data is None:
        st.warning("Please generate or upload some data first!")
        return
    
    # Generation parameters
    col1, col2 = st.columns(2)
    
    with col1:
        max_length = st.slider("Max Length", 50, 300, 150)
        num_sequences = st.slider("Number of Sequences", 1, 5, 2)
    
    with col2:
        temperature = st.slider("Temperature", 0.1, 2.0, 0.8, 0.1)
        custom_prompt = st.text_area(
            "Custom Prompt Template", 
            "Convert this data to natural language: {data}",
            help="Use {data} as placeholder for the formatted data"
        )
    
    if st.button("Generate Text", type="primary"):
        try:
            with st.spinner("Generating text..."):
                # Update generator config
                st.session_state.generator.config.max_length = max_length
                st.session_state.generator.config.num_return_sequences = num_sequences
                st.session_state.generator.config.temperature = temperature
                
                # Generate text for each data record
                generated_texts = []
                for pair in st.session_state.sample_data:
                    texts = st.session_state.generator.generate_text(
                        pair.table_data,
                        custom_prompt
                    )
                    generated_texts.extend(texts)
                
                st.session_state.generated_texts = generated_texts
                st.success(f"Generated {len(generated_texts)} text sequences!")
        
        except Exception as e:
            st.error(f"Error generating text: {e}")


def display_generated_texts():
    """Display the generated texts."""
    if not st.session_state.generated_texts:
        return
    
    st.subheader("📝 Generated Text")
    
    for i, text in enumerate(st.session_state.generated_texts, 1):
        with st.expander(f"Generated Text {i}"):
            st.write(text)
    
    # Download option
    if st.button("Download Generated Texts"):
        texts_data = {
            "generated_texts": st.session_state.generated_texts,
            "timestamp": pd.Timestamp.now().isoformat()
        }
        
        st.download_button(
            label="Download as JSON",
            data=json.dumps(texts_data, indent=2),
            file_name="generated_texts.json",
            mime="application/json"
        )


def create_visualizations():
    """Create visualizations for the data."""
    if st.session_state.sample_data is None:
        return
    
    st.subheader("📈 Data Visualizations")
    
    # Convert data to DataFrame
    rows = []
    for pair in st.session_state.sample_data:
        row = pair.table_data.copy()
        row['data_type'] = pair.metadata.get('data_type', 'unknown')
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Create visualizations based on data type
    if 'sales' in df.columns and 'profit' in df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.scatter(df, x='sales', y='profit', 
                           color='product', title='Sales vs Profit')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.bar(df, x='product', y='sales', title='Sales by Product')
            st.plotly_chart(fig, use_container_width=True)
    
    elif 'revenue' in df.columns and 'profit' in df.columns:
        fig = px.scatter(df, x='revenue', y='profit', 
                        color='sector', title='Revenue vs Profit by Sector')
        st.plotly_chart(fig, use_container_width=True)
    
    elif 'wins' in df.columns and 'losses' in df.columns:
        fig = px.bar(df, x='team', y=['wins', 'losses'], 
                    title='Team Performance', barmode='group')
        st.plotly_chart(fig, use_container_width=True)


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Table-to-Text Generation",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 Table-to-Text Generation")
    st.markdown("Convert structured tabular data into natural language text using AI")
    
    # Initialize session state
    initialize_session_state()
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        if st.button("Load Model", type="primary"):
            load_model()
        
        st.markdown("---")
        st.markdown("### Model Status")
        if st.session_state.generator:
            st.success("✅ Model Loaded")
        else:
            st.error("❌ Model Not Loaded")
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["Data Input", "Text Generation", "Results", "Visualizations"])
    
    with tab1:
        create_sample_data_interface()
        st.markdown("---")
        create_custom_data_interface()
        
        if st.session_state.sample_data:
            display_data_table(st.session_state.sample_data)
    
    with tab2:
        generate_text_interface()
    
    with tab3:
        display_generated_texts()
    
    with tab4:
        create_visualizations()
    
    # Footer
    st.markdown("---")
    st.markdown(
        "Built with ❤️ using Streamlit, Transformers, and PyTorch | "
        "Powered by Hugging Face 🤗"
    )


if __name__ == "__main__":
    main()
