# Reflection (≤1 page)

**Những loại lỗi nào khó phát hiện nhất và vì sao?**

Những trường hợp khó nhất là các lỗi AI-infra và lineage ở mức tinh vi. Feature skew và embedding drift có thể nằm rất gần với phân bố bình thường đã được hiệu chuẩn, nên một ngưỡng đơn giản có thể bỏ sót hoặc báo quá nhiều trên các sự kiện sạch. Các bất thường ở lineage cũng khó vì một số lỗi giống như vấn đề runtime, trong khi một số khác là cấu trúc (thiếu upstream hoặc output bị treo), do đó bộ phát hiện cần kết hợp nhiều tín hiệu thay vì chỉ phụ thuộc vào một trường dữ liệu.

**Nếu có một lượt làm lại, bạn sẽ thay đổi tradeoff giữa chi phí và phạm vi phát hiện như thế nào?**

Mình sẽ giữ chiến lược một lần gọi tool cho mỗi sự kiện trong chạy chính, nhưng sẽ dành thêm một phần ngân sách cho việc duy trì một baseline nhẹ theo thời gian trên các sự kiện gần nhau, ví dụ như rolling baseline ngắn. Điều này sẽ tăng độ nhạy với drift tinh vi mà không làm chi phí bùng nổ, đồng thời làm bộ phát hiện ít phụ thuộc vào một ngưỡng tĩnh cho mỗi pillar.
