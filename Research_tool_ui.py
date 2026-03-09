from langchain_core.prompts import PromptTemplate,load_prompt
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
import streamlit as st
from dotenv import load_dotenv
load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    temperature=0.7)

Model = ChatHuggingFace(llm = llm)

st.header('Research Tool Assistant')

paper_input = st.selectbox(" Select Reserch Paper Name",["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis", "ImageNet Classification with Deep Convolutional Neural Networks (AlexNet)", "Deep Residual Learning for Image Recognition (ResNet)", "Generative Adversarial Networks (GANs)", "Sequence to Sequence Learning with Neural Networks", "Long Short-Term Memory", "Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks (DCGAN)", "Dropout: A Simple Way to Prevent Neural Networks from Overfitting", "Adam: A Method for Stochastic Optimization", "YOLO: Unified, Real-Time Object Detection", "Fast R-CNN", "Mask R-CNN", "Neural Machine Translation by Jointly Learning to Align and Translate", "Denoising Diffusion Probabilistic Models (DDPM)", "Score-Based Generative Modeling through Stochastic Differential Equations", "StyleGAN: A Style-Based Generator Architecture for Generative Adversarial Networks", "Variational Auto-Encoders (VAE): Auto-Encoding Variational Bayes", "Vision Transformer (ViT): An Image is Worth 16x16 Words", "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", "T5: Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "CLIP: Learning Transferable Visual Models from Natural Language Supervision", "A Mathematical Theory of Communication", "Q-Learning", "Policy Gradient Methods for Reinforcement Learning", "AlphaGo: Mastering the Game of Go with Deep Neural Networks and Tree Search", "AlphaZero: A General Reinforcement Learning Algorithm that Masters Games", "PaLM: Scaling Language Modeling with Pathways", "LaMDA: Language Models for Dialog Applications", "Stable Diffusion: Latent Diffusion Models for Generative AI", "DALL-E: Zero-Shot Text-to-Image Generation", "Whisper: Robust Speech Recognition", "Word2Vec: Distributed Representations of Words and Phrases", "GloVe: Global Vectors for Word Representation", "Dyna: Integrated Architecture for Learning, Planning and Reacting", "Hierarchical Reinforcement Learning with the MAXQ Value Function Decomposition", "Learning to Reinforcement Learn", "Multi-Agent Reinforcement Learning: A Survey", "Concrete Problems in AI Safety", "The Malicious Use of AI: Forecasting, Prevention, and Mitigation", "BigBench: A Diverse Benchmark for Language Models", "GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding", "SuperGLUE: A Stickier Benchmark for General Language Understanding Evaluation", "Bitcoin: A Peer-to-Peer Electronic Cash System", "Ethereum: A Next-Generation Smart Contract and Decentralized Application Platform", "Ouroboros: Provably Secure Proof-of-Stake", "Algorand: Scaling Byzantine Agreements for Cryptocurrencies", "Zerocash: Decentralized Anonymous Payments from Bitcoin", "Tezos: A Self-Amending Crypto-Ledger Protocol", "Solana: A New Architecture for Scalable Blockchain", "Reinforcement Learning: An Introduction", "The Elements of Statistical Learning", "MNIST: Database of Handwritten Digits"])

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = load_prompt('template.json')

if st.button('Summarize'):
    chain = template | Model
    response = chain.invoke({
        "paper_input": paper_input,
        "style_input": style_input,
        "length_input": length_input
    })
    st.write(response.content)