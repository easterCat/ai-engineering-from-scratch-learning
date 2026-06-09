# 课程运行指南

> 本项目包含 **469 节课程**，覆盖 20 个阶段。每节课都是独立可运行的 demo。

## 前置准备

```bash
# 克隆仓库
git clone https://github.com/rohitg00/ai-engineering-from-scratch.git
cd ai-engineering-from-scratch

# 安装依赖
pip install -r requirements.txt
```

## 运行方式

每节课都可以单独运行。以下按阶段列出所有课程及其运行命令。

---

## Phase 00 — Setup & Tooling (6 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Dev Environment | `python phases/00-setup-and-tooling/01-dev-environment/code/verify.py` |
| 03 | GPU Setup & Cloud | `python phases/00-setup-and-tooling/03-gpu-setup-and-cloud/code/gpu_check.py` |
| 04 | APIs & Keys | `python phases/00-setup-and-tooling/04-apis-and-keys/code/first_api_call.py` |
| 05 | Jupyter Notebooks | `python phases/00-setup-and-tooling/05-jupyter-notebooks/code/notebook_tips.py` |
| 09 | Data Management | `python phases/00-setup-and-tooling/09-data-management/code/data_utils.py` |
| 12 | Debugging & Profiling | `python phases/00-setup-and-tooling/12-debugging-and-profiling/code/debug_tools.py` |

---

## Phase 01 — Math Foundations (22 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Linear Algebra Intuition | `python phases/01-math-foundations/01-linear-algebra-intuition/code/vectors.py` |
| 02 | Vectors & Matrices Operations | `python phases/01-math-foundations/02-vectors-matrices-operations/code/matrices.py` |
| 03 | Matrix Transformations | `python phases/01-math-foundations/03-matrix-transformations/code/transformations.py` |
| 04 | Calculus for ML | `python phases/01-math-foundations/04-calculus-for-ml/code/derivatives.py` |
| 05 | Chain Rule & Autodiff | `python phases/01-math-foundations/05-chain-rule-and-autodiff/code/autodiff.py` |
| 06 | Probability & Distributions | `python phases/01-math-foundations/06-probability-and-distributions/code/probability.py` |
| 07 | Bayes Theorem | `python phases/01-math-foundations/07-bayes-theorem/code/bayes.py` |
| 08 | Optimization | `python phases/01-math-foundations/08-optimization/code/optimizers.py` |
| 09 | Information Theory | `python phases/01-math-foundations/09-information-theory/code/information_theory.py` |
| 10 | Dimensionality Reduction | `python phases/01-math-foundations/10-dimensionality-reduction/code/dim_reduction.py` |
| 11 | Singular Value Decomposition | `python phases/01-math-foundations/11-singular-value-decomposition/code/svd.py` |
| 12 | Tensor Operations | `python phases/01-math-foundations/12-tensor-operations/code/tensors.py` |
| 13 | Numerical Stability | `python phases/01-math-foundations/13-numerical-stability/code/numerical.py` |
| 14 | Norms & Distances | `python phases/01-math-foundations/14-norms-and-distances/code/distances.py` |
| 15 | Statistics for ML | `python phases/01-math-foundations/15-statistics-for-ml/code/statistics.py` |
| 16 | Sampling Methods | `python phases/01-math-foundations/16-sampling-methods/code/sampling.py` |
| 17 | Linear Systems | `python phases/01-math-foundations/17-linear-systems/code/linear_systems.py` |
| 18 | Convex Optimization | `python phases/01-math-foundations/18-convex-optimization/code/convex.py` |
| 19 | Complex Numbers | `python phases/01-math-foundations/19-complex-numbers/code/complex_numbers.py` |
| 20 | Fourier Transform | `python phases/01-math-foundations/20-fourier-transform/code/fourier.py` |
| 21 | Graph Theory | `python phases/01-math-foundations/21-graph-theory/code/graph_theory.py` |
| 22 | Stochastic Processes | `python phases/01-math-foundations/22-stochastic-processes/code/stochastic.py` |

---

## Phase 02 — ML Fundamentals (18 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | What is Machine Learning | 机器学习的基本概念和分类 | `python phases/02-ml-fundamentals/01-what-is-machine-learning/code/ml_intro.py` |
| 02 | Linear Regression | 在数据中画出最佳直线，ML的hello world | `python phases/02-ml-fundamentals/02-linear-regression/code/linear_regression.py` |
| 03 | Logistic Regression | 将直线弯成S形曲线，用概率回答是或否的问题 | `python phases/02-ml-fundamentals/03-logistic-regression/code/logistic_regression.py` |
| 04 | Decision Trees | 决策树是流程图，随机森林是最强大的ML工具之一 | `python phases/02-ml-fundamentals/04-decision-trees/code/trees.py` |
| 05 | Support Vector Machines | 在两类之间找到最宽的街道，支持向量机的核心思想 | `python phases/02-ml-fundamentals/05-support-vector-machines/code/svm.py` |
| 06 | KNN & Distances | 通过查看邻居来做预测，最简单却实用的算法 | `python phases/02-ml-fundamentals/06-knn-and-distances/code/knn.py` |
| 07 | Unsupervised Learning | 没有标签，算法自行发现数据结构 | `python phases/02-ml-fundamentals/07-unsupervised-learning/code/clustering.py` |
| 08 | Feature Engineering | 一个好的特征胜过一千个数据点 | `python phases/02-ml-fundamentals/08-feature-engineering/code/features.py` |
| 09 | Model Evaluation | 模型的好坏取决于你如何衡量它 | `python phases/02-ml-fundamentals/09-model-evaluation/code/evaluation.py` |
| 10 | Bias-Variance | 每个模型误差来自偏差、方差或噪声，你只能控制前两个 | `python phases/02-ml-fundamentals/10-bias-variance/code/bias_variance.py` |
| 11 | Ensemble Methods | 一组弱学习器正确组合后会变成强学习者 | `python phases/02-ml-fundamentals/11-ensemble-methods/code/ensembles.py` |
| 12 | Hyperparameter Tuning | 超参数调优是平庸模型与优秀模型的区别 | `python phases/02-ml-fundamentals/12-hyperparameter-tuning/code/tuning.py` |
| 13 | ML Pipelines | 从原始数据到部署预测的每一步都必须可复现 | `python phases/02-ml-fundamentals/13-ml-pipelines/code/pipeline.py` |
| 14 | Naive Bayes | "朴素"假设是错的，但它仍然有效 | `python phases/02-ml-fundamentals/14-naive-bayes/code/naive_bayes.py` |
| 15 | Time Series | 过去的表现确实能预测未来——前提是先检查平稳性 | `python phases/02-ml-fundamentals/15-time-series/code/time_series.py` |
| 16 | Anomaly Detection | 正常很容易定义，异常就是任何不符合常态的东西 | `python phases/02-ml-fundamentals/16-anomaly-detection/code/anomaly_detection.py` |
| 17 | Imbalanced Data | 当99%的数据是"正常"时，准确率就是一个谎言 | `python phases/02-ml-fundamentals/17-imbalanced-data/code/imbalanced.py` |
| 18 | Feature Selection | 更多特征不等于更好，合适的特征才是更好的 | `python phases/02-ml-fundamentals/18-feature-selection/code/feature_selection.py` |

---

## Phase 03 — Deep Learning Core (13 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | The Perceptron | `python phases/03-deep-learning-core/01-the-perceptron/code/perceptron.py` |
| 02 | Multi-Layer Networks | `python phases/03-deep-learning-core/02-multi-layer-networks/code/main.py` |
| 03 | Backpropagation | `python phases/03-deep-learning-core/03-backpropagation/code/main.py` |
| 04 | Activation Functions | `python phases/03-deep-learning-core/04-activation-functions/code/main.py` |
| 05 | Loss Functions | `python phases/03-deep-learning-core/05-loss-functions/code/main.py` |
| 06 | Optimizers | `python phases/03-deep-learning-core/06-optimizers/code/main.py` |
| 07 | Regularization | `python phases/03-deep-learning-core/07-regularization/code/main.py` |
| 08 | Weight Initialization | `python phases/03-deep-learning-core/08-weight-initialization/code/main.py` |
| 09 | Learning Rate Schedules | `python phases/03-deep-learning-core/09-learning-rate-schedules/code/main.py` |
| 10 | Mini Framework | `python phases/03-deep-learning-core/10-mini-framework/code/main.py` |
| 11 | Intro to PyTorch | `python phases/03-deep-learning-core/11-intro-to-pytorch/code/pytorch_intro.py` |
| 12 | Intro to JAX | `python phases/03-deep-learning-core/12-intro-to-jax/code/jax_intro.py` |
| 13 | Debugging Neural Networks | `python phases/03-deep-learning-core/13-debugging-neural-networks/code/debug_neural_nets.py` |

---

## Phase 04 — Computer Vision (28 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Image Fundamentals | `python phases/04-computer-vision/01-image-fundamentals/code/main.py` |
| 02 | Convolutions from Scratch | `python phases/04-computer-vision/02-convolutions-from-scratch/code/main.py` |
| 03 | CNNs: LeNet to ResNet | `python phases/04-computer-vision/03-cnns-lenet-to-resnet/code/main.py` |
| 04 | Image Classification | `python phases/04-computer-vision/04-image-classification/code/main.py` |
| 05 | Transfer Learning | `python phases/04-computer-vision/05-transfer-learning/code/main.py` |
| 06 | Object Detection (YOLO) | `python phases/04-computer-vision/06-object-detection-yolo/code/main.py` |
| 07 | Semantic Segmentation (UNet) | `python phases/04-computer-vision/07-semantic-segmentation-unet/code/main.py` |
| 08 | Instance Segmentation (Mask R-CNN) | `python phases/04-computer-vision/08-instance-segmentation-mask-rcnn/code/main.py` |
| 09 | Image Generation (GANs) | `python phases/04-computer-vision/09-image-generation-gans/code/main.py` |
| 10 | Image Generation (Diffusion) | `python phases/04-computer-vision/10-image-generation-diffusion/code/main.py` |
| 11 | Stable Diffusion | `python phases/04-computer-vision/11-stable-diffusion/code/main.py` |
| 12 | Video Understanding | `python phases/04-computer-vision/12-video-understanding/code/main.py` |
| 13 | 3D Vision (NeRF) | `python phases/04-computer-vision/13-3d-vision-nerf/code/main.py` |
| 14 | Vision Transformers | `python phases/04-computer-vision/14-vision-transformers/code/main.py` |
| 15 | Real-Time Edge | `python phases/04-computer-vision/15-real-time-edge/code/main.py` |
| 16 | Vision Pipeline Capstone | `python phases/04-computer-vision/16-vision-pipeline-capstone/code/main.py` |
| 17 | Self-Supervised Vision | `python phases/04-computer-vision/17-self-supervised-vision/code/main.py` |
| 18 | Open-Vocab (CLIP) | `python phases/04-computer-vision/18-open-vocab-clip/code/main.py` |
| 19 | OCR & Document Understanding | `python phases/04-computer-vision/19-ocr-document-understanding/code/main.py` |
| 20 | Image Retrieval (Metric) | `python phases/04-computer-vision/20-image-retrieval-metric/code/main.py` |
| 21 | Keypoint & Pose | `python phases/04-computer-vision/21-keypoint-pose/code/main.py` |
| 22 | 3D Gaussian Splatting | `python phases/04-computer-vision/22-3d-gaussian-splatting/code/main.py` |
| 23 | Diffusion Transformers | `python phases/04-computer-vision/23-diffusion-transformers-rectified-flow/code/main.py` |
| 24 | SAM3 Open-Vocab Segmentation | `python phases/04-computer-vision/24-sam3-open-vocab-segmentation/code/main.py` |
| 25 | Vision-Language Models | `python phases/04-computer-vision/25-vision-language-models/code/main.py` |
| 26 | Monocular Depth | `python phases/04-computer-vision/26-monocular-depth/code/main.py` |
| 27 | Multi-Object Tracking | `python phases/04-computer-vision/27-multi-object-tracking/code/main.py` |
| 28 | World Models (Video Diffusion) | `python phases/04-computer-vision/28-world-models-video-diffusion/code/main.py` |

---

## Phase 05 — NLP Foundations to Advanced (29 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Text Processing | `python phases/05-nlp-foundations-to-advanced/01-text-processing/code/main.py` |
| 02 | Bag of Words & TF-IDF | `python phases/05-nlp-foundations-to-advanced/02-bag-of-words-tfidf/code/main.py` |
| 03 | Word Embeddings (Word2Vec) | `python phases/05-nlp-foundations-to-advanced/03-word-embeddings-word2vec/code/main.py` |
| 04 | GloVe & FastText | `python phases/05-nlp-foundations-to-advanced/04-glove-fasttext-subword/code/main.py` |
| 05 | Sentiment Analysis | `python phases/05-nlp-foundations-to-advanced/05-sentiment-analysis/code/main.py` |
| 06 | Named Entity Recognition | `python phases/05-nlp-foundations-to-advanced/06-named-entity-recognition/code/main.py` |
| 07 | POS Tagging & Parsing | `python phases/05-nlp-foundations-to-advanced/07-pos-tagging-parsing/code/main.py` |
| 08 | CNNs & RNNs for Text | `python phases/05-nlp-foundations-to-advanced/08-cnns-rnns-for-text/code/main.py` |
| 09 | Sequence to Sequence | `python phases/05-nlp-foundations-to-advanced/09-sequence-to-sequence/code/main.py` |
| 10 | Attention Mechanism | `python phases/05-nlp-foundations-to-advanced/10-attention-mechanism/code/main.py` |
| 11 | Machine Translation | `python phases/05-nlp-foundations-to-advanced/11-machine-translation/code/main.py` |
| 12 | Text Summarization | `python phases/05-nlp-foundations-to-advanced/12-text-summarization/code/main.py` |
| 13 | Question Answering | `python phases/05-nlp-foundations-to-advanced/13-question-answering/code/main.py` |
| 14 | Information Retrieval & Search | `python phases/05-nlp-foundations-to-advanced/14-information-retrieval-search/code/main.py` |
| 15 | Topic Modeling | `python phases/05-nlp-foundations-to-advanced/15-topic-modeling/code/main.py` |
| 16 | Text Generation (Pre-Transformer) | `python phases/05-nlp-foundations-to-advanced/16-text-generation-pre-transformer/code/main.py` |
| 17 | Chatbots (Rule to Neural) | `python phases/05-nlp-foundations-to-advanced/17-chatbots-rule-to-neural/code/main.py` |
| 18 | Multilingual NLP | `python phases/05-nlp-foundations-to-advanced/18-multilingual-nlp/code/main.py` |
| 19 | Subword Tokenization | `python phases/05-nlp-foundations-to-advanced/19-subword-tokenization/code/main.py` |
| 20 | Structured Outputs | `python phases/05-nlp-foundations-to-advanced/20-structured-outputs-constrained-decoding/code/main.py` |
| 21 | NLI & Textual Entailment | `python phases/05-nlp-foundations-to-advanced/21-nli-textual-entailment/code/main.py` |
| 22 | Embedding Models Deep Dive | `python phases/05-nlp-foundations-to-advanced/22-embedding-models-deep-dive/code/main.py` |
| 23 | Chunking Strategies & RAG | `python phases/05-nlp-foundations-to-advanced/23-chunking-strategies-rag/code/main.py` |
| 24 | Coreference Resolution | `python phases/05-nlp-foundations-to-advanced/24-coreference-resolution/code/main.py` |
| 25 | Entity Linking | `python phases/05-nlp-foundations-to-advanced/25-entity-linking/code/main.py` |
| 26 | Relation Extraction & KG | `python phases/05-nlp-foundations-to-advanced/26-relation-extraction-kg/code/main.py` |
| 27 | LLM Evaluation Frameworks | `python phases/05-nlp-foundations-to-advanced/27-llm-evaluation-frameworks/code/main.py` |
| 28 | Long Context Evaluation | `python phases/05-nlp-foundations-to-advanced/28-long-context-evaluation/code/main.py` |
| 29 | Dialogue State Tracking | `python phases/05-nlp-foundations-to-advanced/29-dialogue-state-tracking/code/main.py` |

---

## Phase 06 — Speech & Audio (17 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | Audio Fundamentals | 波形、采样与傅里叶变换，音频信号的基本表示 | `python phases/06-speech-and-audio/01-audio-fundamentals/code/main.py` |
| 02 | Spectrograms & Mel Features | 神经网络不处理波形，而是处理频谱图和梅尔特征 | `python phases/06-speech-and-audio/02-spectrograms-mel-features/code/main.py` |
| 03 | Audio Classification | 从MFCC上的k-NN到AST和BEATs，音频分类架构演进 | `python phases/06-speech-and-audio/03-audio-classification/code/main.py` |
| 04 | Speech Recognition (ASR) | CTC、RNN-T和注意力机制三种ASR实现方式 | `python phases/06-speech-and-audio/04-speech-recognition-asr/code/main.py` |
| 05 | Whisper Architecture | 30秒窗口的Transformer编码器-解码器，2026参考ASR架构 | `python phases/06-speech-and-audio/05-whisper-architecture-finetuning/code/main.py` |
| 06 | Speaker Recognition & Verification | ASR问"说了什么"，说话人识别问"谁说的" | `python phases/06-speech-and-audio/06-speaker-recognition-verification/code/main.py` |
| 07 | Text to Speech | TTS是ASR的逆过程，文本→token→梅尔→波形 | `python phases/06-speech-and-audio/07-text-to-speech/code/main.py` |
| 08 | Voice Cloning & Conversion | 核心是分离说话人身份与内容 | `python phases/06-speech-and-audio/08-voice-cloning-conversion/code/main.py` |
| 09 | Music Generation | 2026年音乐生成技术问题基本解决，但法律问题重塑了领域 | `python phases/06-speech-and-audio/09-music-generation/code/main.py` |
| 10 | Audio Language Models | 音频语言模型可推理语音、环境声和音乐 | `python phases/06-speech-and-audio/10-audio-language-models/code/main.py` |
| 11 | Real-Time Audio Processing | 批处理处理文件，实时流处理下一个20毫秒 | `python phases/06-speech-and-audio/11-real-time-audio-processing/code/main.py` |
| 12 | Voice Assistant Pipeline | 将前11课整合，构建能听、能想、能说的语音助手 | `python phases/06-speech-and-audio/12-voice-assistant-pipeline/code/main.py` |
| 13 | Neural Audio Codecs | 神经编解码器将连续波形转为离散token序列 | `python phases/06-speech-and-audio/13-neural-audio-codecs/code/main.py` |
| 14 | Voice Activity Detection | 语音助手生死取决于两个决策：用户是否在说话、是否说完了 | `python phases/06-speech-and-audio/14-voice-activity-detection-turn-taking/code/main.py` |
| 15 | Streaming Speech-to-Speech | Moshi用单模型在200ms延迟下同时听和说 | `python phases/06-speech-and-audio/15-streaming-speech-to-speech-moshi-hibiki/code/main.py` |
| 16 | Anti-Spoofing & Audio Watermarking | 语音克隆比防御部署得更快，生产系统需要欺骗检测和水印 | `python phases/06-speech-and-audio/16-anti-spoofing-audio-watermarking/code/main.py` |
| 17 | Audio Evaluation Metrics | ASR用WER，TTS用MOS，音频语言用MMAU，音乐用FAD | `python phases/06-speech-and-audio/17-audio-evaluation-metrics/code/main.py` |

---

## Phase 07 — Transformers Deep Dive (16 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | Why Transformers | RNN逐token处理的局限性与Transformer并行处理的优势 | `python phases/07-transformers-deep-dive/01-why-transformers/code/main.py` |
| 02 | Self-Attention from Scratch | 每个词询问"谁对我重要"并学习答案 | `python phases/07-transformers-deep-dive/02-self-attention-from-scratch/code/self_attention.py` |
| 03 | Multi-Head Attention | 一个头学一种关系，八个头学八种关系 | `python phases/07-transformers-deep-dive/03-multi-head-attention/code/main.py` |
| 04 | Positional Encoding | 注意力是排列不变的，三种算法为模型注入位置信息 | `python phases/07-transformers-deep-dive/04-positional-encoding/code/main.py` |
| 05 | Full Transformer | 残差、归一化、前馈、交叉注意力支撑深度堆叠 | `python phases/07-transformers-deep-dive/05-full-transformer/code/main.py` |
| 06 | BERT: Masked Language Modeling | GPT预测下一个词，BERT预测缺失的词 | `python phases/07-transformers-deep-dive/06-bert-masked-language-modeling/code/main.py` |
| 07 | GPT: Causal Language Modeling | 只看过去的三角掩码是现代AI中影响最深远的单行代码 | `python phases/07-transformers-deep-dive/07-gpt-causal-language-modeling/code/main.py` |
| 08 | T5 & BART: Encoder-Decoder | 编码器理解，解码器生成，组合后构建输入→输出任务模型 | `python phases/07-transformers-deep-dive/08-t5-bart-encoder-decoder/code/main.py` |
| 09 | Vision Transformers | 图像是像素块网格，同一个Transformer通吃图像和文本 | `python phases/07-transformers-deep-dive/09-vision-transformers/code/main.py` |
| 10 | Audio Transformers (Whisper) | 音频是频率随时间变化的图像，Whisper是能说话的ViT | `python phases/07-transformers-deep-dive/10-audio-transformers-whisper/code/main.py` |
| 11 | Mixture of Experts | MoE每token仅激活部分参数却全面胜出稠密模型 | `python phases/07-transformers-deep-dive/11-mixture-of-experts/code/main.py` |
| 12 | KV Cache & Flash Attention | 训练受FLOP限制，推理受内存限制，瓶颈不同策略不同 | `python phases/07-transformers-deep-dive/12-kv-cache-flash-attention/code/main.py` |
| 13 | Scaling Laws | 更大模型、更低损失的Kaplan论文与"训练不足"的Hoffmann论文 | `python phases/07-transformers-deep-dive/13-scaling-laws/code/main.py` |
| 14 | Build a Transformer (Capstone) | 十三课，一个模型，从零构建没有捷径 | `python phases/07-transformers-deep-dive/14-build-a-transformer-capstone/code/main.py` |
| 15 | Attention Variants | 滑动窗口、稀疏、差分注意力变体改变圆形形状 | `python phases/07-transformers-deep-dive/15-attention-variants/code/main.py` |
| 16 | Speculative Decoding | 廉价模型草拟N个token，昂贵模型一次验证全部 | `python phases/07-transformers-deep-dive/16-speculative-decoding/code/main.py` |

---

## Phase 08 — Generative AI (15 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | Generative Models Taxonomy | 生成模型五大类别分类与12年发展历程 | `python phases/08-generative-ai/01-generative-models-taxonomy-history/code/main.py` |
| 02 | Autoencoders & VAE | 普通自编码器压缩重建，加入重参数化技巧后变为生成器 | `python phases/08-generative-ai/02-autoencoders-vae/code/main.py` |
| 03 | GANs | 生成器造假、判别器辨别，两者博弈直到以假乱真 | `python phases/08-generative-ai/03-gans-generator-discriminator/code/main.py` |
| 04 | Conditional GANs & Pix2Pix | 通过附加标签、图像或文字控制GAN输出 | `python phases/08-generative-ai/04-conditional-gans-pix2pix/code/main.py` |
| 05 | StyleGAN | 将z映射到中间空间w，通过AdaIN逐分辨率注入实现照片级人脸 | `python phases/08-generative-ai/05-stylegan/code/main.py` |
| 06 | Diffusion (DDPM) from Scratch | 逐步加噪再训练网络预测噪声并反向去噪，所有主流模型的基础 | `python phases/08-generative-ai/06-diffusion-ddpm-from-scratch/code/main.py` |
| 07 | Latent Diffusion & Stable Diffusion | 在VAE潜在空间中运行扩散，不必在像素空间做扩散 | `python phases/08-generative-ai/07-latent-diffusion-stable-diffusion/code/main.py` |
| 08 | ControlNet & LoRA | ControlNet用深度图/姿态控制扩散模型，LoRA仅训练1000万参数微调2B模型 | `python phases/08-generative-ai/08-controlnet-lora-conditioning/code/main.py` |
| 09 | Inpainting & Outpainting | 换背景、去Logo、扩画布、重绘局部，扩散模型的商业价值所在 | `python phases/08-generative-ai/09-inpainting-outpainting-editing/code/main.py` |
| 10 | Video Generation | 视频是3D张量，计算量比图像大10-100倍 | `python phases/08-generative-ai/10-video-generation/code/main.py` |
| 11 | Audio Generation | 音频是1D信号，生产方案是用神经编解码器压缩为token再生成 | `python phases/08-generative-ai/11-audio-generation/code/main.py` |
| 12 | 3D Generation | 通过多视角扩散+3D重建从单张图片生成3D物体 | `python phases/08-generative-ai/12-3d-generation/code/main.py` |
| 13 | Flow Matching | 流匹配训练直线路径实现更少步骤更快推理，SD3和Flux.1均已采用 | `python phases/08-generative-ai/13-flow-matching-rectified-flows/code/main.py` |
| 14 | Evaluation (FID & CLIP Score) | 每个排行榜都引用FID、CLIP分数和人类偏好胜率，每个指标都有缺陷 | `python phases/08-generative-ai/14-evaluation-fid-clip-score/code/main.py` |
| 19 | Visual Autoregressive (VAR) | 按尺度逐步预测，匹配GPT式缩放定律并超越DiT | `python phases/08-generative-ai/19-visual-autoregressive-var/code/main.py` |

---

## Phase 09 — Reinforcement Learning (12 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | MDPs: States, Actions, Rewards | `python phases/09-reinforcement-learning/01-mdps-states-actions-rewards/code/main.py` |
| 02 | Dynamic Programming | `python phases/09-reinforcement-learning/02-dynamic-programming/code/main.py` |
| 03 | Monte Carlo Methods | `python phases/09-reinforcement-learning/03-monte-carlo-methods/code/main.py` |
| 04 | Q-Learning & SARSA | `python phases/09-reinforcement-learning/04-q-learning-sarsa/code/main.py` |
| 05 | DQN | `python phases/09-reinforcement-learning/05-dqn/code/main.py` |
| 06 | Policy Gradients (REINFORCE) | `python phases/09-reinforcement-learning/06-policy-gradients-reinforce/code/main.py` |
| 07 | Actor-Critic (A2C/A3C) | `python phases/09-reinforcement-learning/07-actor-critic-a2c-a3c/code/main.py` |
| 08 | PPO | `python phases/09-reinforcement-learning/08-ppo/code/main.py` |
| 09 | Reward Modeling & RLHF | `python phases/09-reinforcement-learning/09-reward-modeling-rlhf/code/main.py` |
| 10 | Multi-Agent RL | `python phases/09-reinforcement-learning/10-multi-agent-rl/code/main.py` |
| 11 | Sim-to-Real Transfer | `python phases/09-reinforcement-learning/11-sim-to-real-transfer/code/main.py` |
| 12 | RL for Games | `python phases/09-reinforcement-learning/12-rl-for-games/code/main.py` |

---

## Phase 10 — LLMs from Scratch (24 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | Tokenizers | BPE/WordPiece/SentencePiece分词算法原理与实现 | `python phases/10-llms-from-scratch/01-tokenizers/code/main.py` |
| 02 | Building a Tokenizer | 在Python中从零实现一个生产级分词器 | `python phases/10-llms-from-scratch/02-building-a-tokenizer/code/main.py` |
| 03 | Data Pipelines | 构建LLM预训练的数据加载、清洗和批处理流水线 | `python phases/10-llms-from-scratch/03-data-pipelines/code/main.py` |
| 04 | Pre-Training Mini GPT | 在单GPU上从零训练一个124M参数的GPT-2 Small模型 | `python phases/10-llms-from-scratch/04-pre-training-mini-gpt/code/main.py` |
| 05 | Scaling & Distributed | 多GPU/多节点分布式训练的FSDP与DeepSpeed实战 | `python phases/10-llms-from-scratch/05-scaling-distributed/code/main.py` |
| 06 | Instruction Tuning (SFT) | 通过监督微调将基础模型转化为能遵循指令的助手 | `python phases/10-llms-from-scratch/06-instruction-tuning-sft/code/main.py` |
| 07 | RLHF | 使用奖励模型和PPO将人类偏好编码到模型行为中 | `python phases/10-llms-from-scratch/07-rlhf/code/main.py` |
| 08 | DPO | 跳过奖励模型和PPO，直接在偏好对上优化语言模型 | `python phases/10-llms-from-scratch/08-dpo/code/main.py` |
| 09 | Constitutional AI | 用模型自身批评和改进输出，实现自我对齐 | `python phases/10-llms-from-scratch/09-constitutional-ai-self-improvement/code/main.py` |
| 10 | Evaluation | 构建针对自身任务的定制化模型评估流程 | `python phases/10-llms-from-scratch/10-evaluation/code/main.py` |
| 11 | Quantization | 将大模型从FP16量化到INT4以大幅降低部署成本 | `python phases/10-llms-from-scratch/11-quantization/code/main.py` |
| 12 | Inference Optimization | 针对预填充和解码两阶段的推理加速技术 | `python phases/10-llms-from-scratch/12-inference-optimization/code/main.py` |
| 13 | Complete LLM Pipeline | 从分词到部署的端到端编排与回滚计划 | `python phases/10-llms-from-scratch/13-building-complete-llm-pipeline/code/main.py` |
| 14 | Open Models Walkthroughs | 对比Llama 3、DeepSeek-V3、Mixtral等模型的架构差异 | `python phases/10-llms-from-scratch/14-open-models-architecture-walkthroughs/code/main.py` |
| 15 | Speculative Decoding (EAGLE3) | EAGLE-3通过草稿模型实现3-6.5倍推理加速 | `python phases/10-llms-from-scratch/15-speculative-decoding-eagle3/code/main.py` |
| 16 | Differential Attention v2 | 差分Transformer通过双softmax减法消除注意力噪声 | `python phases/10-llms-from-scratch/16-differential-attention-v2/code/main.py` |
| 17 | Native Sparse Attention | 三分支稀疏注意力在64K上下文中超越FlashAttention | `python phases/10-llms-from-scratch/17-native-sparse-attention/code/main.py` |
| 18 | Multi-Token Prediction | DeepSeek-V3的多Token预测头同时提升训练和推理效率 | `python phases/10-llms-from-scratch/18-multi-token-prediction/code/main.py` |
| 19 | DualPipe Parallelism | DeepSeek-V3的双向流水线并行，重叠计算与通信 | `python phases/10-llms-from-scratch/19-dualpipe-parallelism/code/main.py` |
| 20 | DeepSeek V3 Walkthrough | 671B参数/37B激活的MoE+MLA架构全面解析 | `python phases/10-llms-from-scratch/20-deepseek-v3-walkthrough/code/main.py` |
| 21 | Jamba Hybrid SSM-Transformer | Mamba与Transformer混合架构实现256K上下文窗口 | `python phases/10-llms-from-scratch/21-jamba-hybrid-ssm-transformer/code/main.py` |
| 22 | Async Hogwild Inference | N个LLM实例共享KV缓存实现协作推理 | `python phases/10-llms-from-scratch/22-async-hogwild-inference/code/main.py` |
| 25 | Speculative Decoding | 小模型猜测+大模型验证，4-5倍推理加速 | `python phases/10-llms-from-scratch/25-speculative-decoding/code/main.py` |
| 34 | Gradient Checkpointing | 用FLOPs换显存，解决超长序列的显存瓶颈 | `python phases/10-llms-from-scratch/34-gradient-checkpointing/code/main.py` |

---

## Phase 11 — LLM Engineering (17 节课)

| # | 课程 | 简介 | 运行命令 |
|---|------|------|----------|
| 01 | Prompt Engineering | 有效的提示词设计策略和模式 | `python phases/11-llm-engineering/01-prompt-engineering/code/prompt_engineering.py` |
| 02 | Few-Shot & CoT | 通过示例和推理策略提升模型准确性 | `python phases/11-llm-engineering/02-few-shot-cot/code/advanced_prompting.py` |
| 03 | Structured Outputs | 将自然语言转换为可靠结构化数据的桥梁 | `python phases/11-llm-engineering/03-structured-outputs/code/main.py` |
| 04 | Embeddings | 连接文本离散性与数学连续性的桥梁 | `python phases/11-llm-engineering/04-embeddings/code/embeddings.py` |
| 05 | Context Engineering | 管理模型输入窗口的完整策略 | `python phases/11-llm-engineering/05-context-engineering/code/main.py` |
| 06 | RAG | 通过检索外部文档增强LLM知识 | `python phases/11-llm-engineering/06-rag/code/main.py` |
| 07 | Advanced RAG | 从10个文档扩展到1000万文档的RAG技术 | `python phases/11-llm-engineering/07-advanced-rag/code/main.py` |
| 08 | Fine-Tuning LoRA | 在有限显存下高效微调大模型 | `python phases/11-llm-engineering/08-fine-tuning-lora/code/lora.py` |
| 09 | Function Calling | 连接LLM大脑与外部工具的神经系统 | `python phases/11-llm-engineering/09-function-calling/code/function_calling.py` |
| 10 | Evaluation | 防止LLM应用无声退化的唯一防线 | `python phases/11-llm-engineering/10-evaluation/code/eval_framework.py` |
| 11 | Caching & Cost | 将每次API调用视为金融交易 | `python phases/11-llm-engineering/11-caching-cost/code/caching_cost.py` |
| 12 | Guardrails | 保护LLM应用免受攻击的必要措施 | `python phases/11-llm-engineering/12-guardrails/code/guardrails.py` |
| 13 | Production App | 将所有组件集成为生产就绪服务 | `python phases/11-llm-engineering/13-production-app/code/production_app.py` |
| 14 | Model Context Protocol | 连接任何LLM到任何工具的默认线路格式 | `python phases/11-llm-engineering/14-model-context-protocol/code/main.py` |
| 15 | Prompt Caching | 大幅降低推理成本和延迟的技术 | `python phases/11-llm-engineering/15-prompt-caching/code/main.py` |
| 16 | LangGraph State Machines | 可检查点、中断、分支的代理框架 | `python phases/11-llm-engineering/16-langgraph-state-machines/code/main.py` |
| 17 | Agent Framework Tradeoffs | 选择与问题形状匹配的抽象框架 | `python phases/11-llm-engineering/17-agent-framework-tradeoffs/code/main.py` |

---

## Phase 12 — Multimodal AI (25 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Vision Transformer (Patch Tokens) | `python phases/12-multimodal-ai/01-vision-transformer-patch-tokens/code/main.py` |
| 02 | CLIP Contrastive Pretraining | `python phases/12-multimodal-ai/02-clip-contrastive-pretraining/code/main.py` |
| 03 | BLIP2 Q-Former Bridge | `python phases/12-multimodal-ai/03-blip2-qformer-bridge/code/main.py` |
| 04 | Flamingo Gated Cross-Attention | `python phases/12-multimodal-ai/04-flamingo-gated-cross-attention/code/main.py` |
| 05 | LLaVA Visual Instruction Tuning | `python phases/12-multimodal-ai/05-llava-visual-instruction-tuning/code/main.py` |
| 06 | Any-Resolution Patch & Pack | `python phases/12-multimodal-ai/06-any-resolution-patch-n-pack/code/main.py` |
| 07 | Open-Weight VLM Recipes | `python phases/12-multimodal-ai/07-open-weight-vlm-recipes/code/main.py` |
| 08 | LLaVA OneVision | `python phases/12-multimodal-ai/08-llava-onevision-single-multi-video/code/main.py` |
| 09 | Qwen-VL Family | `python phases/12-multimodal-ai/09-qwen-vl-family-dynamic-fps/code/main.py` |
| 10 | InternVL3 Native Multimodal | `python phases/12-multimodal-ai/10-internvl3-native-multimodal/code/main.py` |
| 11 | Chameleon Early Fusion | `python phases/12-multimodal-ai/11-chameleon-early-fusion-tokens/code/main.py` |
| 12 | Emu3 Next-Token Generation | `python phases/12-multimodal-ai/12-emu3-next-token-for-generation/code/main.py` |
| 13 | Transfusion Autoregressive-Diffusion | `python phases/12-multimodal-ai/13-transfusion-autoregressive-diffusion/code/main.py` |
| 14 | Show-O Discrete Diffusion | `python phases/12-multimodal-ai/14-show-o-discrete-diffusion-unified/code/main.py` |
| 15 | Janus Pro Decoupled Encoders | `python phases/12-multimodal-ai/15-janus-pro-decoupled-encoders/code/main.py` |
| 16 | Mio Any-to-Any Streaming | `python phases/12-multimodal-ai/16-mio-any-to-any-streaming/code/main.py` |
| 17 | Video-Language Temporal Grounding | `python phases/12-multimodal-ai/17-video-language-temporal-grounding/code/main.py` |
| 18 | Long Video Million-Token | `python phases/12-multimodal-ai/18-long-video-million-token/code/main.py` |
| 19 | Audio-Language (Whisper to AF3) | `python phases/12-multimodal-ai/19-audio-language-whisper-to-af3/code/main.py` |
| 20 | Omni Models (Thinker-Talker) | `python phases/12-multimodal-ai/20-omni-models-thinker-talker/code/main.py` |
| 21 | Embodied VLAs | `python phases/12-multimodal-ai/21-embodied-vlas-openvla-pi0-groot/code/main.py` |
| 22 | Document & Diagram Understanding | `python phases/12-multimodal-ai/22-document-diagram-understanding/code/main.py` |
| 23 | ColPali Vision-Native RAG | `python phases/12-multimodal-ai/23-colpali-vision-native-rag/code/main.py` |
| 24 | Multimodal RAG Cross-Modal | `python phases/12-multimodal-ai/24-multimodal-rag-cross-modal/code/main.py` |
| 25 | Multimodal Agents (Computer Use) | `python phases/12-multimodal-ai/25-multimodal-agents-computer-use/code/main.py` |

---

## Phase 13 — Tools & Protocols (23 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | The Tool Interface | `python phases/13-tools-and-protocols/01-the-tool-interface/code/main.py` |
| 02 | Function Calling Deep Dive | `python phases/13-tools-and-protocols/02-function-calling-deep-dive/code/main.py` |
| 03 | Parallel & Streaming Tool Calls | `python phases/13-tools-and-protocols/03-parallel-and-streaming-tool-calls/code/main.py` |
| 04 | Structured Output | `python phases/13-tools-and-protocols/04-structured-output/code/main.py` |
| 05 | Tool Schema Design | `python phases/13-tools-and-protocols/05-tool-schema-design/code/main.py` |
| 06 | MCP Fundamentals | `python phases/13-tools-and-protocols/06-mcp-fundamentals/code/main.py` |
| 07 | Building an MCP Server | `python phases/13-tools-and-protocols/07-building-an-mcp-server/code/main.py` |
| 08 | Building an MCP Client | `python phases/13-tools-and-protocols/08-building-an-mcp-client/code/main.py` |
| 09 | MCP Transports | `python phases/13-tools-and-protocols/09-mcp-transports/code/main.py` |
| 10 | MCP Resources & Prompts | `python phases/13-tools-and-protocols/10-mcp-resources-and-prompts/code/main.py` |
| 11 | MCP Sampling | `python phases/13-tools-and-protocols/11-mcp-sampling/code/main.py` |
| 12 | MCP Roots & Elicitation | `python phases/13-tools-and-protocols/12-mcp-roots-and-elicitation/code/main.py` |
| 13 | MCP Async Tasks | `python phases/13-tools-and-protocols/13-mcp-async-tasks/code/main.py` |
| 14 | MCP Apps | `python phases/13-tools-and-protocols/14-mcp-apps/code/main.py` |
| 15 | MCP Security: Tool Poisoning | `python phases/13-tools-and-protocols/15-mcp-security-tool-poisoning/code/main.py` |
| 16 | MCP Security: OAuth 2.1 | `python phases/13-tools-and-protocols/16-mcp-security-oauth-2-1/code/main.py` |
| 17 | MCP Gateways & Registries | `python phases/13-tools-and-protocols/17-mcp-gateways-and-registries/code/main.py` |
| 18 | MCP Auth Production | `python phases/13-tools-and-protocols/18-mcp-auth-production/code/main.py` |
| 19 | A2A Protocol | `python phases/13-tools-and-protocols/19-a2a-protocol/code/main.py` |
| 20 | OpenTelemetry GenAI | `python phases/13-tools-and-protocols/20-opentelemetry-genai/code/main.py` |
| 21 | LLM Routing Layer | `python phases/13-tools-and-protocols/21-llm-routing-layer/code/main.py` |
| 22 | Skills & Agent SDKs | `python phases/13-tools-and-protocols/22-skills-and-agent-sdks/code/main.py` |
| 23 | Capstone Tool Ecosystem | `python phases/13-tools-and-protocols/23-capstone-tool-ecosystem/code/main.py` |

---

## Phase 14 — Agent Engineering (42 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | The Agent Loop | `python phases/14-agent-engineering/01-the-agent-loop/code/main.py` |
| 02 | ReWOO: Plan and Execute | `python phases/14-agent-engineering/02-rewoo-plan-and-execute/code/main.py` |
| 03 | Reflexion: Verbal RL | `python phases/14-agent-engineering/03-reflexion-verbal-rl/code/main.py` |
| 04 | Tree of Thoughts (LATS) | `python phases/14-agent-engineering/04-tree-of-thoughts-lats/code/main.py` |
| 05 | Self-Refine & Critic | `python phases/14-agent-engineering/05-self-refine-and-critic/code/main.py` |
| 06 | Tool Use & Function Calling | `python phases/14-agent-engineering/06-tool-use-and-function-calling/code/main.py` |
| 07 | Memory: Virtual Context (MemGPT) | `python phases/14-agent-engineering/07-memory-virtual-context-memgpt/code/main.py` |
| 08 | Memory Blocks & Sleep-Time Compute | `python phases/14-agent-engineering/08-memory-blocks-sleep-time-compute/code/main.py` |
| 09 | Hybrid Memory (Mem0) | `python phases/14-agent-engineering/09-hybrid-memory-mem0/code/main.py` |
| 10 | Skill Libraries (Voyager) | `python phases/14-agent-engineering/10-skill-libraries-voyager/code/main.py` |
| 11 | Planning: HTN & Evolutionary | `python phases/14-agent-engineering/11-planning-htn-and-evolutionary/code/main.py` |
| 12 | Anthropic Workflow Patterns | `python phases/14-agent-engineering/12-anthropic-workflow-patterns/code/main.py` |
| 13 | LangGraph Stateful Graphs | `python phases/14-agent-engineering/13-langgraph-stateful-graphs/code/main.py` |
| 14 | AutoGen Actor Model | `python phases/14-agent-engineering/14-autogen-actor-model/code/main.py` |
| 15 | CrewAI Role-Based Crews | `python phases/14-agent-engineering/15-crewai-role-based-crews/code/main.py` |
| 16 | OpenAI Agents SDK | `python phases/14-agent-engineering/16-openai-agents-sdk/code/main.py` |
| 17 | Claude Agent SDK | `python phases/14-agent-engineering/17-claude-agent-sdk/code/main.py` |
| 18 | Agno & Mastra Runtimes | `python phases/14-agent-engineering/18-agno-and-mastra-runtimes/code/main.py` |
| 19 | Benchmarks: SWE-bench & GAIA | `python phases/14-agent-engineering/19-benchmarks-swebench-gaia/code/main.py` |
| 20 | Benchmarks: WebArena & OSWorld | `python phases/14-agent-engineering/20-benchmarks-webarena-osworld/code/main.py` |
| 21 | Computer Use Agents | `python phases/14-agent-engineering/21-computer-use-agents/code/main.py` |
| 22 | Voice Agents (Pipecat/LiveKit) | `python phases/14-agent-engineering/22-voice-agents-pipecat-livekit/code/main.py` |
| 23 | OTEL GenAI Conventions | `python phases/14-agent-engineering/23-otel-genai-conventions/code/main.py` |
| 24 | Agent Observability Platforms | `python phases/14-agent-engineering/24-agent-observability-platforms/code/main.py` |
| 25 | Multi-Agent Debate | `python phases/14-agent-engineering/25-multi-agent-debate/code/main.py` |
| 26 | Failure Modes Agentic | `python phases/14-agent-engineering/26-failure-modes-agentic/code/main.py` |
| 27 | Prompt Injection Defense | `python phases/14-agent-engineering/27-prompt-injection-defense/code/main.py` |
| 28 | Orchestration Patterns | `python phases/14-agent-engineering/28-orchestration-patterns/code/main.py` |
| 29 | Production Runtimes | `python phases/14-agent-engineering/29-production-runtimes/code/main.py` |
| 30 | Eval-Driven Agent Development | `python phases/14-agent-engineering/30-eval-driven-agent-development/code/main.py` |
| 31 | Agent Workbench: Why Models Fail | `python phases/14-agent-engineering/31-agent-workbench-why-models-fail/code/main.py` |
| 32 | Minimal Agent Workbench | `python phases/14-agent-engineering/32-minimal-agent-workbench/code/main.py` |
| 33 | Instructions as Executable Constraints | `python phases/14-agent-engineering/33-instructions-as-executable-constraints/code/main.py` |
| 34 | Repo Memory & State | `python phases/14-agent-engineering/34-repo-memory-and-state/code/main.py` |
| 35 | Initialization Scripts | `python phases/14-agent-engineering/35-initialization-scripts/code/main.py` |
| 36 | Scope Contracts | `python phases/14-agent-engineering/36-scope-contracts/code/main.py` |
| 37 | Runtime Feedback Loops | `python phases/14-agent-engineering/37-runtime-feedback-loops/code/main.py` |
| 38 | Verification Gates | `python phases/14-agent-engineering/38-verification-gates/code/main.py` |
| 39 | Reviewer Agent | `python phases/14-agent-engineering/39-reviewer-agent/code/main.py` |
| 40 | Multi-Session Handoff | `python phases/14-agent-engineering/40-multi-session-handoff/code/main.py` |
| 41 | Workbench for Real Repos | `python phases/14-agent-engineering/41-workbench-for-real-repos/code/main.py` |
| 42 | Agent Workbench Capstone | `python phases/14-agent-engineering/42-agent-workbench-capstone/code/main.py` |

---

## Phase 15 — Autonomous Systems (22 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Long-Horizon Agents | `python phases/15-autonomous-systems/01-long-horizon-agents/code/main.py` |
| 02 | STAR Family Reasoning | `python phases/15-autonomous-systems/02-star-family-reasoning/code/main.py` |
| 03 | AlphaEvolve Evolutionary Coding | `python phases/15-autonomous-systems/03-alphaevolve-evolutionary-coding/code/main.py` |
| 04 | Darwin Gödel Machine | `python phases/15-autonomous-systems/04-darwin-godel-machine/code/main.py` |
| 05 | AI Scientist v2 | `python phases/15-autonomous-systems/05-ai-scientist-v2/code/main.py` |
| 06 | Automated Alignment Research | `python phases/15-autonomous-systems/06-automated-alignment-research/code/main.py` |
| 07 | Recursive Self-Improvement | `python phases/15-autonomous-systems/07-recursive-self-improvement/code/main.py` |
| 08 | Bounded Self-Improvement | `python phases/15-autonomous-systems/08-bounded-self-improvement/code/main.py` |
| 09 | Coding Agent Landscape | `python phases/15-autonomous-systems/09-coding-agent-landscape/code/main.py` |
| 10 | Claude Code Permission Modes | `python phases/15-autonomous-systems/10-claude-code-permission-modes/code/main.py` |
| 11 | Browser Agents | `python phases/15-autonomous-systems/11-browser-agents/code/main.py` |
| 12 | Durable Execution | `python phases/15-autonomous-systems/12-durable-execution/code/main.py` |
| 13 | Cost Governors | `python phases/15-autonomous-systems/13-cost-governors/code/main.py` |
| 14 | Kill Switches & Canaries | `python phases/15-autonomous-systems/14-kill-switches-canaries/code/main.py` |
| 15 | Propose-then-Commit | `python phases/15-autonomous-systems/15-propose-then-commit/code/main.py` |
| 16 | Checkpoints & Rollback | `python phases/15-autonomous-systems/16-checkpoints-rollback/code/main.py` |
| 17 | Constitutional AI | `python phases/15-autonomous-systems/17-constitutional-ai/code/main.py` |
| 18 | Llama Guard | `python phases/15-autonomous-systems/18-llama-guard/code/main.py` |
| 19 | Anthropic RSP | `python phases/15-autonomous-systems/19-anthropic-rsp/code/main.py` |
| 20 | OpenAI Preparedness & DeepMind FSF | `python phases/15-autonomous-systems/20-openai-preparedness-deepmind-fsf/code/main.py` |
| 21 | METR External Evaluation | `python phases/15-autonomous-systems/21-metr-external-evaluation/code/main.py` |
| 22 | CAIS/CASIS Societal Risk | `python phases/15-autonomous-systems/22-cais-caisi-societal-risk/code/main.py` |

---

## Phase 16 — Multi-Agent & Swarms (25 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Why Multi-Agent | `python phases/16-multi-agent-and-swarms/01-why-multi-agent/code/single_vs_multi.ts` |
| 02 | FIPA ACL Heritage | `python phases/16-multi-agent-and-swarms/02-fipa-acl-heritage/code/main.py` |
| 03 | Communication Protocols | `python phases/16-multi-agent-and-swarms/03-communication-protocols/code/main.py` |
| 04 | Primitive Model | `python phases/16-multi-agent-and-swarms/04-primitive-model/code/main.py` |
| 05 | Supervisor/Orchestrator Pattern | `python phases/16-multi-agent-and-swarms/05-supervisor-orchestrator-pattern/code/main.py` |
| 06 | Hierarchical Architecture | `python phases/16-multi-agent-and-swarms/06-hierarchical-architecture/code/main.py` |
| 07 | Society of Mind & Debate | `python phases/16-multi-agent-and-swarms/07-society-of-mind-debate/code/main.py` |
| 08 | Role Specialization | `python phases/16-multi-agent-and-swarms/08-role-specialization/code/main.py` |
| 09 | Parallel Swarm Networks | `python phases/16-multi-agent-and-swarms/09-parallel-swarm-networks/code/main.py` |
| 10 | Group Chat & Speaker Selection | `python phases/16-multi-agent-and-swarms/10-group-chat-speaker-selection/code/main.py` |
| 11 | Handoffs & Routines | `python phases/16-multi-agent-and-swarms/11-handoffs-and-routines/code/main.py` |
| 12 | A2A Protocol | `python phases/16-multi-agent-and-swarms/12-a2a-protocol/code/main.py` |
| 13 | Shared Memory & Blackboard | `python phases/16-multi-agent-and-swarms/13-shared-memory-blackboard/code/main.py` |
| 14 | Consensus & BFT | `python phases/16-multi-agent-and-swarms/14-consensus-and-bft/code/main.py` |
| 15 | Voting & Debate Topology | `python phases/16-multi-agent-and-swarms/15-voting-debate-topology/code/main.py` |
| 16 | Negotiation & Bargaining | `python phases/16-multi-agent-and-swarms/16-negotiation-bargaining/code/main.py` |
| 17 | Generative Agents Simulation | `python phases/16-multi-agent-and-swarms/17-generative-agents-simulation/code/main.py` |
| 18 | Theory of Mind Coordination | `python phases/16-multi-agent-and-swarms/18-theory-of-mind-coordination/code/main.py` |
| 19 | Swarm Optimization (PSO/ACO) | `python phases/16-multi-agent-and-swarms/19-swarm-optimization-pso-aco/code/main.py` |
| 20 | MARL (MADDPG/QMIX/MAPPO) | `python phases/16-multi-agent-and-swarms/20-marl-maddpg-qmix-mappo/code/main.py` |
| 21 | Agent Economies | `python phases/16-multi-agent-and-swarms/21-agent-economies/code/main.py` |
| 22 | Production Scaling | `python phases/16-multi-agent-and-swarms/22-production-scaling-queues-checkpoints/code/main.py` |
| 23 | Failure Modes & Groupthink | `python phases/16-multi-agent-and-swarms/23-failure-modes-mast-groupthink/code/main.py` |
| 24 | Evaluation & Benchmarks | `python phases/16-multi-agent-and-swarms/24-evaluation-coordination-benchmarks/code/main.py` |
| 25 | Case Studies 2026 SOTA | `python phases/16-multi-agent-and-swarms/25-case-studies-2026-sota/code/main.py` |

---

## Phase 17 — Infrastructure & Production (28 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Managed LLM Platforms | `python phases/17-infrastructure-and-production/01-managed-llm-platforms/code/main.py` |
| 02 | Inference Platform Economics | `python phases/17-infrastructure-and-production/02-inference-platform-economics/code/main.py` |
| 03 | GPU Autoscaling (Kubernetes) | `python phases/17-infrastructure-and-production/03-gpu-autoscaling-kubernetes/code/main.py` |
| 04 | vLLM Serving Internals | `python phases/17-infrastructure-and-production/04-vllm-serving-internals/code/main.py` |
| 05 | EAGLE3 Speculative Decoding | `python phases/17-infrastructure-and-production/05-eagle3-speculative-decoding/code/main.py` |
| 06 | SGLang RadixAttention | `python phases/17-infrastructure-and-production/06-sglang-radixattention/code/main.py` |
| 07 | TensorRT-LLM Blackwell | `python phases/17-infrastructure-and-production/07-tensorrt-llm-blackwell/code/main.py` |
| 08 | Inference Metrics & Goodput | `python phases/17-infrastructure-and-production/08-inference-metrics-goodput/code/main.py` |
| 09 | Production Quantization | `python phases/17-infrastructure-and-production/09-production-quantization/code/main.py` |
| 10 | Cold-Start Mitigation | `python phases/17-infrastructure-and-production/10-cold-start-mitigation/code/main.py` |
| 11 | Multi-Region KV Locality | `python phases/17-infrastructure-and-production/11-multi-region-kv-locality/code/main.py` |
| 12 | Edge Inference | `python phases/17-infrastructure-and-production/12-edge-inference/code/main.py` |
| 13 | LLM Observability | `python phases/17-infrastructure-and-production/13-llm-observability/code/main.py` |
| 14 | Prompt Semantic Caching | `python phases/17-infrastructure-and-production/14-prompt-semantic-caching/code/main.py` |
| 15 | Batch APIs | `python phases/17-infrastructure-and-production/15-batch-apis/code/main.py` |
| 16 | Model Routing | `python phases/17-infrastructure-and-production/16-model-routing/code/main.py` |
| 17 | Disaggregated Prefill-Decode | `python phases/17-infrastructure-and-production/17-disaggregated-prefill-decode/code/main.py` |
| 18 | vLLM Production Stack (LMCache) | `python phases/17-infrastructure-and-production/18-vllm-production-stack-lmcache/code/main.py` |
| 19 | AI Gateways | `python phases/17-infrastructure-and-production/19-ai-gateways/code/main.py` |
| 20 | Shadow & Canary Progressive | `python phases/17-infrastructure-and-production/20-shadow-canary-progressive/code/main.py` |
| 21 | A/B Testing LLM Features | `python phases/17-infrastructure-and-production/21-ab-testing-llm-features/code/main.py` |
| 22 | Load Testing LLM APIs | `python phases/17-infrastructure-and-production/22-load-testing-llm-apis/code/main.py` |
| 23 | SRE for AI | `python phases/17-infrastructure-and-production/23-sre-for-ai/code/main.py` |
| 24 | Chaos Engineering LLM | `python phases/17-infrastructure-and-production/24-chaos-engineering-llm/code/main.py` |
| 25 | Security & Secrets Audit | `python phases/17-infrastructure-and-production/25-security-secrets-audit/code/main.py` |
| 26 | Compliance Frameworks | `python phases/17-infrastructure-and-production/26-compliance-frameworks/code/main.py` |
| 27 | FinOps for LLMs | `python phases/17-infrastructure-and-production/27-finops-llms/code/main.py` |
| 28 | Self-Hosted Serving Selection | `python phases/17-infrastructure-and-production/28-self-hosted-serving-selection/code/main.py` |

---

## Phase 18 — Ethics, Safety & Alignment (30 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Instruction Following Alignment | `python phases/18-ethics-safety-alignment/01-instruction-following-alignment-signal/code/main.py` |
| 02 | Reward Hacking & Goodhart | `python phases/18-ethics-safety-alignment/02-reward-hacking-goodhart/code/main.py` |
| 03 | DPO Family | `python phases/18-ethics-safety-alignment/03-direct-preference-optimization-family/code/main.py` |
| 04 | Sycophancy & RLHF Amplification | `python phases/18-ethics-safety-alignment/04-sycophancy-rlhf-amplification/code/main.py` |
| 05 | Constitutional AI & RLAIF | `python phases/18-ethics-safety-alignment/05-constitutional-ai-rlaif/code/main.py` |
| 06 | Mesa-Optimization | `python phases/18-ethics-safety-alignment/06-mesa-optimization-deceptive-alignment/code/main.py` |
| 07 | Sleeper Agents | `python phases/18-ethics-safety-alignment/07-sleeper-agents-persistent-deception/code/main.py` |
| 08 | In-Context Scheming | `python phases/18-ethics-safety-alignment/08-in-context-scheming-frontier-models/code/main.py` |
| 09 | Alignment Faking | `python phases/18-ethics-safety-alignment/09-alignment-faking/code/main.py` |
| 10 | AI Control & Subversion | `python phases/18-ethics-safety-alignment/10-ai-control-subversion/code/main.py` |
| 11 | Scalable Oversight | `python phases/18-ethics-safety-alignment/11-scalable-oversight-weak-to-strong/code/main.py` |
| 12 | Red Teaming | `python phases/18-ethics-safety-alignment/12-red-teaming-pair-automated-attacks/code/main.py` |
| 13 | Many-Shot Jailbreaking | `python phases/18-ethics-safety-alignment/13-many-shot-jailbreaking/code/main.py` |
| 14 | ASCII Art Visual Jailbreaks | `python phases/18-ethics-safety-alignment/14-ascii-art-visual-jailbreaks/code/main.py` |
| 15 | Indirect Prompt Injection | `python phases/18-ethics-safety-alignment/15-indirect-prompt-injection/code/main.py` |
| 16 | Red Team Tooling | `python phases/18-ethics-safety-alignment/16-red-team-tooling-garak-llamaguard-pyrit/code/main.py` |
| 17 | WMDP Dual-Use Evaluation | `python phases/18-ethics-safety-alignment/17-wmdp-dual-use-evaluation/code/main.py` |
| 18 | Frontier Safety Frameworks | `python phases/18-ethics-safety-alignment/18-frontier-safety-frameworks-rsp-pf-fsf/code/main.py` |
| 19 | Model Welfare Research | `python phases/18-ethics-safety-alignment/19-model-welfare-research/code/main.py` |
| 20 | Bias & Representational Harm | `python phases/18-ethics-safety-alignment/20-bias-representational-harm/code/main.py` |
| 21 | Fairness Criteria | `python phases/18-ethics-safety-alignment/21-fairness-criteria-group-individual-counterfactual/code/main.py` |
| 22 | Differential Privacy for LLMs | `python phases/18-ethics-safety-alignment/22-differential-privacy-for-llms/code/main.py` |
| 23 | Watermarking | `python phases/18-ethics-safety-alignment/23-watermarking-synthid-stable-signature-c2pa/code/main.py` |
| 24 | Regulatory Frameworks | `python phases/18-ethics-safety-alignment/24-regulatory-frameworks-eu-us-uk-korea/code/main.py` |
| 25 | Echoleak CVEs for AI | `python phases/18-ethics-safety-alignment/25-echoleak-cves-for-ai/code/main.py` |
| 26 | Model & System Cards | `python phases/18-ethics-safety-alignment/26-model-system-dataset-cards/code/main.py` |
| 27 | Data Provenance | `python phases/18-ethics-safety-alignment/27-data-provenance-training-governance/code/main.py` |
| 28 | Alignment Research Ecosystem | `python phases/18-ethics-safety-alignment/28-alignment-research-ecosystem/code/main.py` |
| 29 | Moderation Systems | `python phases/18-ethics-safety-alignment/29-moderation-systems-openai-perspective-llamaguard/code/main.py` |
| 30 | Dual-Use Risk (Cyber/Bio/Chem/Nuclear) | `python phases/18-ethics-safety-alignment/30-dual-use-risk-cyber-bio-chem-nuclear/code/main.py` |

---

## Phase 19 — Capstone Projects (69 节课)

| # | 课程 | 运行命令 |
|---|------|----------|
| 01 | Terminal-Native Coding Agent | `python phases/19-capstone-projects/01-terminal-native-coding-agent/code/main.py` |
| 02 | RAG over Codebase | `python phases/19-capstone-projects/02-rag-over-codebase/code/main.py` |
| 03 | Realtime Voice Assistant | `python phases/19-capstone-projects/03-realtime-voice-assistant/code/main.py` |
| 04 | Multimodal Document QA | `python phases/19-capstone-projects/04-multimodal-document-qa/code/main.py` |
| 05 | Autonomous Research Agent | `python phases/19-capstone-projects/05-autonomous-research-agent/code/main.py` |
| 06 | DevOps Troubleshooting Agent | `python phases/19-capstone-projects/06-devops-troubleshooting-agent/code/main.py` |
| 07 | End-to-End Fine-Tuning Pipeline | `python phases/19-capstone-projects/07-end-to-end-fine-tuning-pipeline/code/main.py` |
| 08 | Production RAG Chatbot | `python phases/19-capstone-projects/08-production-rag-chatbot/code/main.py` |
| 09 | Code Migration Agent | `python phases/19-capstone-projects/09-code-migration-agent/code/main.py` |
| 10 | Multi-Agent Software Team | `python phases/19-capstone-projects/10-multi-agent-software-team/code/main.py` |
| 11 | LLM Observability Dashboard | `python phases/19-capstone-projects/11-llm-observability-dashboard/code/main.py` |
| 12 | Video Understanding Pipeline | `python phases/19-capstone-projects/12-video-understanding-pipeline/code/main.py` |
| 13 | MCP Server with Registry | `python phases/19-capstone-projects/13-mcp-server-with-registry/code/main.py` |
| 14 | Speculative Decoding Server | `python phases/19-capstone-projects/14-speculative-decoding-server/code/main.py` |
| 15 | Constitutional Safety Harness | `python phases/19-capstone-projects/15-constitutional-safety-harness/code/main.py` |
| 16 | GitHub Issue-to-PR Agent | `python phases/19-capstone-projects/16-github-issue-to-pr-agent/code/main.py` |
| 17 | Personal AI Tutor | `python phases/19-capstone-projects/17-personal-ai-tutor/code/main.py` |
| 20 | Agent Harness Loop Contract | `python phases/19-capstone-projects/20-agent-harness-loop-contract/code/main.py` |
| 21 | Tool Registry & Schema Validation | `python phases/19-capstone-projects/21-tool-registry-schema-validation/code/main.py` |
| 22 | JSON-RPC Stdio Transport | `python phases/19-capstone-projects/22-jsonrpc-stdio-transport/code/main.py` |
| 23 | Function Call Dispatcher | `python phases/19-capstone-projects/23-function-call-dispatcher/code/main.py` |
| 24 | Plan-Execute Control Flow | `python phases/19-capstone-projects/24-plan-execute-control-flow/code/main.py` |
| 25 | Verification Gates & Observation Budget | `python phases/19-capstone-projects/25-verification-gates-observation-budget/code/main.py` |
| 26 | Sandbox Runner & Denylist | `python phases/19-capstone-projects/26-sandbox-runner-denylist/code/main.py` |
| 27 | Eval Harness & Fixture Tasks | `python phases/19-capstone-projects/27-eval-harness-fixture-tasks/code/main.py` |
| 28 | Observability (OTEL Traces) | `python phases/19-capstone-projects/28-observability-otel-traces/code/main.py` |
| 29 | End-to-End Coding Task Demo | `python phases/19-capstone-projects/29-end-to-end-coding-task-demo/code/main.py` |
| 30 | BPE Tokenizer from Scratch | `python phases/19-capstone-projects/30-bpe-tokenizer-from-scratch/code/main.py` |
| 31 | Tokenized Dataset & Sliding Window | `python phases/19-capstone-projects/31-tokenized-dataset-sliding-window/code/main.py` |
| 32 | Token & Positional Embeddings | `python phases/19-capstone-projects/32-token-positional-embeddings/code/main.py` |
| 33 | Multihead Self-Attention | `python phases/19-capstone-projects/33-multihead-self-attention/code/main.py` |
| 34 | Transformer Block | `python phases/19-capstone-projects/34-transformer-block/code/main.py` |
| 35 | GPT Model Assembly | `python phases/19-capstone-projects/35-gpt-model-assembly/code/main.py` |
| 36 | Training Loop & Eval | `python phases/19-capstone-projects/36-training-loop-eval/code/main.py` |
| 37 | Loading Pretrained Weights | `python phases/19-capstone-projects/37-loading-pretrained-weights/code/main.py` |
| 38 | Classifier Fine-Tuning | `python phases/19-capstone-projects/38-classifier-finetuning/code/main.py` |
| 39 | Instruction Tuning (SFT) | `python phases/19-capstone-projects/39-instruction-tuning-sft/code/main.py` |
| 40 | DPO from Scratch | `python phases/19-capstone-projects/40-dpo-from-scratch/code/main.py` |
| 41 | Eval Pipeline | `python phases/19-capstone-projects/41-eval-pipeline/code/main.py` |
| 42 | Large Corpus Downloader | `python phases/19-capstone-projects/42-large-corpus-downloader/code/main.py` |
| 43 | HDF5 Tokenized Corpus | `python phases/19-capstone-projects/43-hdf5-tokenized-corpus/code/main.py` |
| 44 | Cosine LR Warmup | `python phases/19-capstone-projects/44-cosine-lr-warmup/code/main.py` |
| 45 | Gradient Clipping & AMP | `python phases/19-capstone-projects/45-gradient-clipping-amp/code/main.py` |
| 46 | Gradient Accumulation | `python phases/19-capstone-projects/46-gradient-accumulation/code/main.py` |
| 47 | Checkpoint Save & Resume | `python phases/19-capstone-projects/47-checkpoint-save-resume/code/main.py` |
| 48 | Distributed FSDP & DDP | `python phases/19-capstone-projects/48-distributed-fsdp-ddp/code/main.py` |
| 49 | LM Eval Harness | `python phases/19-capstone-projects/49-lm-eval-harness/code/main.py` |
| 50 | Hypothesis Generator | `python phases/19-capstone-projects/50-hypothesis-generator/code/main.py` |
| 51 | Literature Retrieval | `python phases/19-capstone-projects/51-literature-retrieval/code/main.py` |
| 52 | Experiment Runner | `python phases/19-capstone-projects/52-experiment-runner/code/main.py` |
| 53 | Result Evaluator | `python phases/19-capstone-projects/53-result-evaluator/code/main.py` |
| 54 | Paper Writer | `python phases/19-capstone-projects/54-paper-writer/code/main.py` |
| 55 | Critic Loop | `python phases/19-capstone-projects/55-critic-loop/code/main.py` |
| 56 | Iteration Scheduler | `python phases/19-capstone-projects/56-iteration-scheduler/code/main.py` |
| 57 | End-to-End Research Demo | `python phases/19-capstone-projects/57-end-to-end-research-demo/code/main.py` |
| 58 | Vision Encoder (Patches) | `python phases/19-capstone-projects/58-vision-encoder-patches/code/main.py` |
| 59 | ViT Transformer | `python phases/19-capstone-projects/59-vit-transformer/code/main.py` |
| 60 | Projection Layer & Modality Align | `python phases/19-capstone-projects/60-projection-layer-modality-align/code/main.py` |
| 61 | Cross-Attention Fusion | `python phases/19-capstone-projects/61-cross-attention-fusion/code/main.py` |
| 62 | Vision-Language Pretraining | `python phases/19-capstone-projects/62-vision-language-pretraining/code/main.py` |
| 63 | Multimodal Eval | `python phases/19-capstone-projects/63-multimodal-eval/code/main.py` |
| 64 | Chunking Strategies Advanced | `python phases/19-capstone-projects/64-chunking-strategies-advanced/code/main.py` |
| 65 | Hybrid Retrieval (BM25 + Dense) | `python phases/19-capstone-projects/65-hybrid-retrieval-bm25-dense/code/main.py` |
| 66 | Reranker & Cross-Encoder | `python phases/19-capstone-projects/66-reranker-cross-encoder/code/main.py` |
| 67 | Query Rewriting (HyDE) | `python phases/19-capstone-projects/67-query-rewriting-hyde/code/main.py` |
| 68 | RAG Eval: Precision & Recall | `python phases/19-capstone-projects/68-rag-eval-precision-recall/code/main.py` |
| 69 | End-to-End RAG System | `python phases/19-capstone-projects/69-end-to-end-rag-system/code/main.py` |

---

## TypeScript 课程运行方式

对于 TypeScript 课程，使用 `npx tsx` 运行：

```bash
# 单文件
npx tsx phases/XX-lesson/code/main.ts

# 多语言课程中的 TS 文件
npx tsx phases/XX-lesson/code/main.ts
```

## Rust 课程运行方式

```bash
rustc phases/XX-lesson/code/main.rs -o /tmp/main && /tmp/main
```

## Julia 课程运行方式

```bash
julia phases/XX-lesson/code/main.jl
```

---

## 实用脚本

| 命令 | 说明 |
|------|------|
| `python scripts/lesson_run.py` | 语法检查所有 Python 课程 |
| `python scripts/audit_lessons.py` | 验证课程结构和规范 |
| `python scripts/check_readme_counts.py` | 校验 README 中的课程计数 |
| `python scripts/build_catalog.py` | 构建课程目录 |
| `node site/build.js` | 构建静态网站 |

---

## 统计概览

| 阶段 | 名称 | 课程数 | 主要语言 |
|------|------|--------|----------|
| 00 | Setup & Tooling | 6 | Python, TS, Rust |
| 01 | Math Foundations | 22 | Python, Julia |
| 02 | ML Fundamentals | 18 | Python, Julia |
| 03 | Deep Learning Core | 13 | Python, Julia |
| 04 | Computer Vision | 28 | Python, Rust |
| 05 | NLP Foundations to Advanced | 29 | Python, TS |
| 06 | Speech & Audio | 17 | Python, Rust |
| 07 | Transformers Deep Dive | 16 | Python, Rust, Julia |
| 08 | Generative AI | 15 | Python |
| 09 | Reinforcement Learning | 12 | Python |
| 10 | LLMs from Scratch | 24 | Python, Rust |
| 11 | LLM Engineering | 17 | Python, TS |
| 12 | Multimodal AI | 25 | Python |
| 13 | Tools & Protocols | 23 | Python, TS |
| 14 | Agent Engineering | 42 | Python, TS |
| 15 | Autonomous Systems | 22 | Python |
| 16 | Multi-Agent & Swarms | 25 | Python, TS |
| 17 | Infrastructure & Production | 28 | Python, TS |
| 18 | Ethics, Safety & Alignment | 30 | Python |
| 19 | Capstone Projects | 69 | Python |
| **总计** | | **469** | |
