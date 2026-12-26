/// Errors carry Vietnamese messages because they are shown as-is in the web UI and CLI.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("ảnh không hợp lệ hoặc định dạng không hỗ trợ: {0}")]
    Decode(String),

    #[error("ảnh quá lớn: {width}x{height}, tối đa {max_pixels} điểm ảnh")]
    TooLarge {
        width: u32,
        height: u32,
        max_pixels: u64,
    },

    #[error("chưa nạp được mô hình: {0}")]
    ModelUnavailable(String),

    #[error("lỗi suy luận: {0}")]
    Inference(String),

    #[error("lỗi xử lý ảnh: {0}")]
    Image(String),

    #[error("lỗi đọc/ghi: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub(crate) fn image(e: impl std::fmt::Display) -> Self {
        Error::Image(e.to_string())
    }

    pub(crate) fn inference(e: impl std::fmt::Display) -> Self {
        Error::Inference(e.to_string())
    }
}
