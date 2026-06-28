import numpy as np

np.set_printoptions(precision=3, suppress=True)

# =========================
# 1. 设置（沿用你的原始配置）
# =========================
vocab = {"I":0, "love":1, "AI":2, "is":3, "smart":4}
id2word = {i:w for w,i in vocab.items()}
V = len(vocab)
d_model = 8

np.random.seed(1)
embedding_table = np.random.randn(V, d_model)
Wq = np.random.randn(d_model, d_model)
Wk = np.random.randn(d_model, d_model)
Wv = np.random.randn(d_model, d_model)
Wo = np.random.randn(d_model, d_model)
Wout = np.random.randn(d_model, V)

def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def embed(token):
    return embedding_table[vocab[token]].reshape(1, -1)

# =========================
# 2. 模拟输入：假设我们已经有了" I love " 的缓存，现在要处理 "AI"
# =========================
print("=" * 50)
print("当前要处理的词: 'AI'")
print("假设历史的 K 缓存 和 V 缓存 已经存了 'I' 和 'love' 的信息")
print("=" * 50)

# 当前 token
x = embed("AI")  # shape: (1, 8)

# 模拟历史缓存（之前 "I" 和 "love" 留下的 K 和 V）
# 注意：为了演示，这里直接拿 "I" 和 "love" 的嵌入强行算一遍 K,V 作为历史
hist_I = embed("I")
hist_love = embed("love")

# 模拟历史缓存的 K 和 V (形状都是 (2, 8))
K_cache = np.concatenate([hist_I @ Wk, hist_love @ Wk], axis=0)
V_cache = np.concatenate([hist_I @ Wv, hist_love @ Wv], axis=0)
print(f"历史 KV 缓存长度: {len(K_cache)} (代表 'I' 和 'love')")

# =========================
# 3. 开始走 "几个步骤" 的代码
# =========================

# --- 步骤 0: 计算当前 token 的 Q, K, V ---
Q = x @ Wq
K = x @ Wk
V = x @ Wv
print(f"\n[步骤0] 当前 'AI' 的 Q 向量 (前5个数字): {Q[0][:5]}")

# --- 步骤 1: 计算注意力分数 (Q 与所有历史 K 的点积) ---
scores = Q @ K_cache.T  # shape: (1, 2)
print(f"\n[步骤1] 注意力分数 (原始分数):")
print(f"  'AI' 对 'I' 的分数:    {scores[0][0]:.3f}")
print(f"  'AI' 对 'love' 的分数: {scores[0][1]:.3f}")

# --- 步骤 2: Softmax 转成百分比 (权重) ---
weights = softmax(scores)  # shape: (1, 2)
print(f"\n[步骤2] Softmax 后的权重 (百分比):")
print(f"  关注 'I' 的比重:    {weights[0][0]*100:.1f}%")
print(f"  关注 'love' 的比重: {weights[0][1]*100:.1f}%")

# --- 步骤 3: 加权求和 (用权重混合 V 缓存) ---
context_vector = weights @ V_cache  # shape: (1, 8)
print(f"\n[步骤3] 混合后的上下文向量 (前5个数字): {context_vector[0][:5]}")

# --- 步骤 4: 注意力输出投影 (乘 Wo) ---
attn_output = context_vector @ Wo  # shape: (1, 8)
print(f"\n[步骤4] 经过 Wo 投影后 (前5个数字): {attn_output[0][:5]}")

# --- 步骤 5: 映射到词汇表 (乘 Wout 得到 Logits) ---
logits = attn_output @ Wout  # shape: (1, 5)
print(f"\n[步骤5] 映射到词汇表的原始得分 (Logits):")
for i, word in enumerate(vocab.keys()):
    print(f"  {word}: {logits[0][i]:.3f}")

# --- 步骤 6: 转换成概率并采样 ---
probs = softmax(logits)  # shape: (1, 5)
print(f"\n[步骤6] 最终概率分布:")
for i, word in enumerate(vocab.keys()):
    print(f"  {word}: {probs[0][i]*100:.1f}%")

# 采样（随机抽取）
next_id = np.random.choice(len(probs[0]), p=probs[0])
next_word = id2word[next_id]
print(f"\n🎯 最终抽中的下一个词是: '{next_word}' (概率 {probs[0][next_id]*100:.1f}%)")
