import pdfplumber
import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from underthesea import word_tokenize

# Tên file PDF của bạn
PDF_FILE = "832323769-Review-Cong-Ty-xlsx-2.pdf"

# ==========================================
# BƯỚC 1: DATA EXTRACTION (TRÍCH XUẤT)
# ==========================================
def load_data_from_pdf(pdf_path):
    print("--- BẮT ĐẦU GIAI ĐOẠN 1: TRÍCH XUẤT DỮ LIỆU ---")
    data = []
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        print(f"Đang xử lý {total_pages} trang PDF...")
        
        for page in pdf.pages:
            # Trích xuất text
            text = page.extract_text()
            if text:
                lines = text.split('\n')
                for line in lines:
                    line = line.strip()
                    # LỌC SƠ BỘ:
                    # 1. Bỏ dòng quá ngắn (thường là số thứ tự hoặc rác)
                    # 2. Bỏ các header vô nghĩa trong file (dựa trên quan sát file thật)
                    if len(line) > 20 and "Sheet này được tải" not in line and "REVIEW CÔNG TY" not in line:
                        data.append(line)
    
    # Tạo DataFrame
    df = pd.DataFrame(data, columns=['raw_content'])
    print(f"-> Đã thu thập được {len(df)} dòng dữ liệu thô tiềm năng.")
    return df

# ==========================================
# BƯỚC 2: PREPROCESSING (LÀM SẠCH & CHUẨN HÓA)
# ==========================================
def clean_and_tokenize(text):
    if not isinstance(text, str): return ""
    
    # 1. Chuyển về chữ thường
    text = text.lower()
    
    # 2. Loại bỏ ký tự đặc biệt, giữ lại tiếng Việt và số
    # Regex này giữ lại các chữ cái tiếng Việt có dấu
    text = re.sub(r'[^\w\sàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]', ' ', text)
    
    # 3. Loại bỏ khoảng trắng thừa
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 4. Tokenize (Tách từ tiếng Việt): "lương thưởng" -> "lương_thưởng"
    # Đây là bước then chốt trong Data Mining văn bản tiếng Việt
    try:
        return word_tokenize(text, format="text")
    except:
        return text

def preprocess_data(df):
    print("\n--- BẮT ĐẦU GIAI ĐOẠN 2: LÀM SẠCH & TOKENIZE ---")
    # Áp dụng hàm làm sạch cho toàn bộ dữ liệu
    df['clean_content'] = df['raw_content'].apply(clean_and_tokenize)
    
    # Loại bỏ các dòng sau khi làm sạch bị rỗng
    df = df[df['clean_content'].str.len() > 5]
    print(f"-> Dữ liệu sạch còn lại: {len(df)} dòng.")
    return df

# ==========================================
# BƯỚC 3: FEATURE EXTRACTION (TRÍCH ĐẶC TRƯNG)
# ==========================================
def extract_features(df):
    print("\n--- BẮT ĐẦU GIAI ĐOẠN 3: TF-IDF VECTORIZATION ---")
    # Sử dụng TF-IDF để chuyển văn bản thành vector số
    # ngram_range=(1,2): Lấy cả từ đơn và cụm 2 từ (ví dụ: "chế độ", "toxic")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
    
    # Fit dữ liệu vào mô hình
    tfidf_matrix = vectorizer.fit_transform(df['clean_content'])
    
    print(f"-> Kích thước ma trận đặc trưng: {tfidf_matrix.shape}")
    print("(Hàng là số review, Cột là số lượng từ vựng đặc trưng)")
    return vectorizer, tfidf_matrix

# ==========================================
# BƯỚC 4: RECOMMENDATION ENGINE (BỘ LỌC GỢI Ý)
# ==========================================
def find_matching_companies(user_query, df, vectorizer, tfidf_matrix, top_n=5):
    print(f"\n>>> Đang tìm kiếm cho từ khóa: '{user_query}'")
    
    # 1. Xử lý input của người dùng y như cách xử lý dữ liệu database
    query_clean = clean_and_tokenize(user_query)
    
    # 2. Biến đổi input thành vector
    query_vec = vectorizer.transform([query_clean])
    
    # 3. Tính độ tương đồng Cosine (Cosine Similarity)
    # So sánh vector query với toàn bộ vector trong database
    similarity_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # 4. Lấy danh sách index có điểm cao nhất
    top_indices = similarity_scores.argsort()[-top_n:][::-1]
    
    # 5. Hiển thị kết quả
    results_found = False
    print(f"{'ĐỘ KHỚP':<10} | {'NỘI DUNG TÌM THẤY TRONG PDF'}")
    print("-" * 80)
    
    for idx in top_indices:
        score = similarity_scores[idx]
        # Ngưỡng lọc: Chỉ hiện nếu độ tương đồng > 0.05 (tránh rác)
        if score > 0.05:
            results_found = True
            content = df.iloc[idx]['raw_content']
            # Cắt ngắn nếu quá dài để hiển thị đẹp
            display_content = (content[:100] + '...') if len(content) > 100 else content
            print(f"{score:.4f}     | {display_content}")
            
    if not results_found:
        print("Không tìm thấy kết quả phù hợp nào.")

# ==========================================
# CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==========================================
if __name__ == "__main__":
    try:
        # 1. Load và làm sạch dữ liệu
        df_raw = load_data_from_pdf(PDF_FILE)
        df_clean = preprocess_data(df_raw)
        
        # 2. Xây dựng mô hình
        vectorizer_model, feature_matrix = extract_features(df_clean)
        
        # 3. Giao diện người dùng (Console)
        print("\n" + "="*40)
        print("HỆ THỐNG GỢI Ý VIỆC LÀM (DATA MINING)")
        print("Dữ liệu nguồn: Review Công Ty (Real Data)")
        print("="*40)
        
        while True:
            keyword = input("\nNhập từ khóa mong muốn (ví dụ: lương cao, môi trường tốt, thực tập...): ")
            if keyword.lower() in ['exit', 'quit', 'thoát']:
                break
            
            find_matching_companies(keyword, df_clean, vectorizer_model, feature_matrix)
            
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file '{PDF_FILE}'. Hãy đảm bảo file nằm cùng thư mục với code.")
    except Exception as e:
        print(f"LỖI: {str(e)}")