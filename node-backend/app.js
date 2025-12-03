const express = require("express");
const axios = require("axios");
const cors = require("cors");
const path = require("path");

const app = express();

// Cho phép CORS từ frontend
app.use(cors());
app.use(express.json());

// Serve giao diện web từ thư mục /public
app.use(express.static(path.join(__dirname, "public")));

// API mà frontend sẽ gọi
app.post("/api/predict", async (req, res) => {
    try {
        const response = await axios.post("http://localhost:9000/predict", {
            text: req.body.text
        });

        // trả dữ liệu từ Python về cho frontend
        return res.json(response.data);

    } catch (err) {
        console.error("Error calling Python backend:", err.message);
        return res.status(500).json({ error: "Error calling model service" });
    }
});

// chạy server
app.listen(3000, () => {
    console.log("Node backend running on http://localhost:3000");
});
