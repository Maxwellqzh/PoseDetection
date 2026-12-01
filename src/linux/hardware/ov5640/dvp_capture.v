// One armed VGA frame. RGB565 arrives high byte first; DDR stores uint16 little-endian.
module dvp_capture (
    input wire pclk, href, vsync, input wire [7:0] d,
    input wire aclk, aresetn, input wire [4:0] control,
    output wire [4:0] status, inout wire scl, sda, output wire rst_n, pwdn,
    output wire [15:0] m_axis_tdata, output wire [1:0] m_axis_tkeep,
    output wire m_axis_tvalid, m_axis_tlast, input wire m_axis_tready
);
    // PS controls pull-low enables. External pull-ups on J3 supply the high level.
    wire scl_in, sda_in;
    IOBUF scl_pad (.IO(scl),.I(1'b0),.T(!control[0]),.O(scl_in));
    IOBUF sda_pad (.IO(sda),.I(1'b0),.T(!control[1]),.O(sda_in));
    assign rst_n = control[2];
    assign pwdn = control[3];
    (* ASYNC_REG="TRUE" *) reg [2:0] arm_sync=0;
    (* ASYNC_REG="TRUE" *) reg [2:0] reset_sync=0;
    always @(posedge pclk or negedge aresetn)
        if (!aresetn) reset_sync <= 0; else reset_sync <= {reset_sync[1:0],1'b1};
    always @(posedge pclk) arm_sync <= {arm_sync[1:0],control[4]};
    reg vs_q=0, href_q=0, active=0, half=0, accepted=0, bad=0, frame_seen=0;
    reg [7:0] hi;
    reg [9:0] x=0, y=0;
    wire full, empty, wr_busy, rd_busy;
    wire pixel = active && href && !vsync && half;
    wire last = (x==639 && y==479);
    wire [16:0] payload;
    always @(posedge pclk) begin
        vs_q <= vsync;
        href_q <= href;
        if (!reset_sync[2]) begin
            active<=0; accepted<=0; half<=0; bad<=0; frame_seen<=0; x<=0; y<=0;
        end else if (vs_q && !vsync) begin
            // A new request toggles the bit. Only consume it on a fresh frame.
            frame_seen<=~frame_seen;
            active<=arm_sync[2]!=accepted && !wr_busy;
            if (arm_sync[2]!=accepted && !wr_busy) begin
                accepted<=arm_sync[2]; bad<=0;
            end else if (active) bad<=1;
            half<=0; x<=0; y<=0;
        end else if (active) begin
            if (vsync || (pixel && (full || wr_busy || x>=640))) begin
                bad<=1; active<=0;
            end else if (href) begin
                half<=!half;
                if (!half) hi<=d;
                else begin
                    x<=x+1'b1;
                    if (last) active<=0;
                end
            end else if (href_q) begin
                if (half || x!=640) begin bad<=1; active<=0; end
                x<=0; y<=y+1'b1; half<=0;
            end
        end
    end
    xpm_fifo_async #(.FIFO_MEMORY_TYPE("block"),.FIFO_WRITE_DEPTH(2048),
        .WRITE_DATA_WIDTH(17),.READ_DATA_WIDTH(17),.READ_MODE("fwft"),
        .FIFO_READ_LATENCY(0),.CDC_SYNC_STAGES(3),.USE_ADV_FEATURES("0000"),
        .PROG_EMPTY_THRESH(10),.PROG_FULL_THRESH(10)) fifo (
        .rst(!reset_sync[2]),.wr_clk(pclk),.rd_clk(aclk),
        .din({last,hi,d}),.wr_en(pixel && !full && !wr_busy && x<640),
        .full(full),.wr_rst_busy(wr_busy),.empty(empty),.rd_rst_busy(rd_busy),
        .dout(payload),.rd_en(m_axis_tvalid && m_axis_tready),
        .sleep(1'b0),.injectsbiterr(1'b0),.injectdbiterr(1'b0));
    assign {m_axis_tlast,m_axis_tdata}=payload;
    assign m_axis_tkeep=2'b11;
    assign m_axis_tvalid=!empty && !rd_busy;
    (* ASYNC_REG="TRUE" *) reg [4:0] st1=0,st2=0;
    always @(posedge aclk) begin
        st1<={frame_seen,bad,accepted,scl_in,sda_in};
        st2<=st1;
    end
    assign status=st2;
endmodule
