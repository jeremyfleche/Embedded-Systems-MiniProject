----------------------------------------------------------------------------------
-- tb_fir : testbench for the FIR Compiler IP in data_capture_fir
-- Run with: source vivado_part/scripts/sim_fir_tb.tcl  (Vivado Tcl console)
--
-- Feeds a real IMU recording (written by py_code/filters/tb_fir_check.py gen)
-- into the IP exactly like IMU_LH_combine does:
--   6 words per frame (gx gy gz ax ay az), each a ONE-cycle tvalid pulse,
--   WORD_GAP cycles apart, NO waiting for tready (same as the real hardware),
--   then FRAME_GAP idle cycles (STATUS_REG polling in the real design).
-- A word presented while tready = '0' is lost in hardware -> counted as DROPPED.
-- Every output sample is written to OUT_FILE, one signed integer per line.
-- Check the result with:  python tb_fir_check.py check
--
-- Simulation run time: run until it stops by itself ("run all").
----------------------------------------------------------------------------------
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;
use STD.TEXTIO.ALL;

entity tb_fir is
    generic (
        IN_FILE     : string  := "C:/Users/Bimbus/Documents/ES/final_project/py_code/filters/tb/tb_fir_in.txt";
        OUT_FILE    : string  := "C:/Users/Bimbus/Documents/ES/final_project/py_code/filters/tb/tb_fir_out.txt";
        -- width of m_axis_data_tdata: Output_Width rounded up to a multiple of 8
        -- (Output_Width 16 -> 16, Output_Width 17 -> 24)
        OUT_TDATA_W : integer := 24;
        WORD_GAP    : integer := 36;   -- clk cycles between words inside a frame
        FRAME_GAP   : integer := 50    -- idle clk cycles between frames
                                       -- (real design: ~18000; the FIR needs
                                       --  only ~100 per frame, so 50 is enough)
    );
end tb_fir;

architecture sim of tb_fir is
    -- the real clk_div is ~1.9 MHz; the period does not change the behaviour,
    -- only the cycle counts above matter
    constant CLK_PERIOD : time := 10 ns;

    -- fir_tb_ref = standalone copy of fir_compiler_0 from the data_capture_fir
    -- block design, created by vivado_part/scripts/sim_fir_tb.tcl
    component fir_tb_ref
        port (
            aclk               : in  std_logic;
            s_axis_data_tvalid : in  std_logic;
            s_axis_data_tready : out std_logic;
            s_axis_data_tdata  : in  std_logic_vector(15 downto 0);
            m_axis_data_tvalid : out std_logic;
            m_axis_data_tdata  : out std_logic_vector(OUT_TDATA_W - 1 downto 0)
        );
    end component;

    signal clk      : std_logic := '0';
    signal running  : boolean   := true;
    signal s_tvalid : std_logic := '0';
    signal s_tready : std_logic;
    signal s_tdata  : std_logic_vector(15 downto 0) := (others => '0');
    signal m_tvalid : std_logic;
    signal m_tdata  : std_logic_vector(OUT_TDATA_W - 1 downto 0);

    signal n_out       : integer := 0;
    signal first_in_t  : time    := 0 ns;
    signal first_out_t : time    := 0 ns;
begin

    clk <= not clk after CLK_PERIOD / 2 when running else '0';

    dut : fir_tb_ref
        port map (
            aclk               => clk,
            s_axis_data_tvalid => s_tvalid,
            s_axis_data_tready => s_tready,
            s_axis_data_tdata  => s_tdata,
            m_axis_data_tvalid => m_tvalid,
            m_axis_data_tdata  => m_tdata
        );

    ------------------------------------------------------------------ stimulus
    stim : process
        file     fin    : text open read_mode is IN_FILE;
        variable l      : line;
        variable v      : integer;
        variable n_in   : integer := 0;
        variable n_drop : integer := 0;
        variable frame  : integer := 0;
    begin
        for i in 1 to 50 loop               -- let the IP come out of start-up
            wait until rising_edge(clk);
        end loop;

        while not endfile(fin) loop
            readline(fin, l);
            for ch in 0 to 5 loop
                read(l, v);
                s_tdata  <= std_logic_vector(to_signed(v, 16));
                s_tvalid <= '1';
                wait until rising_edge(clk);   -- handshake edge
                -- s_tready read here is the value the IP saw on this edge
                if s_tready /= '1' then
                    n_drop := n_drop + 1;
                    report "DROPPED word: frame " & integer'image(frame) &
                           " channel " & integer'image(ch) severity warning;
                end if;
                if n_in = 0 then
                    first_in_t <= now;
                end if;
                n_in     := n_in + 1;
                s_tvalid <= '0';
                for i in 1 to WORD_GAP - 1 loop
                    wait until rising_edge(clk);
                end loop;
            end loop;
            frame := frame + 1;
            for i in 1 to FRAME_GAP loop
                wait until rising_edge(clk);
            end loop;
        end loop;

        for i in 1 to 200 loop               -- drain the pipeline
            wait until rising_edge(clk);
        end loop;

        report "tb_fir done: frames=" & integer'image(frame) &
               " words in=" & integer'image(n_in) &
               " dropped=" & integer'image(n_drop) &
               " words out=" & integer'image(n_out) &
               " latency=" & integer'image((first_out_t - first_in_t) / CLK_PERIOD) &
               " clk cycles" severity note;
        running <= false;                     -- stops the clock -> simulation ends
        wait;
    end process;

    ------------------------------------------------------------------ output
    capture : process(clk)
        file     fout : text open write_mode is OUT_FILE;
        variable l    : line;
    begin
        if rising_edge(clk) then
            if m_tvalid = '1' then
                if n_out = 0 then
                    first_out_t <= now;
                end if;
                write(l, to_integer(signed(m_tdata)));
                writeline(fout, l);
                n_out <= n_out + 1;
            end if;
        end if;
    end process;

end sim;
