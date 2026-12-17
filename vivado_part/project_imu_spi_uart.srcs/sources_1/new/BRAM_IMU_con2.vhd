----------------------------------------------------------------------------------
-- Module Name: BRAM_IMU_con2 - Behavioral
-- Create Date: 11/16/2026 04:19:15 PM
--
-- Stores one 4 s capture window in BRAM:
--   word 6*k + 0..5 = Gx Gy Gz Ax Ay Az of frame k   (k = 0 .. 415)
--   416 frames * 6 words = 2496 words = 9984 bytes (fits the 32K BRAM range)
--   Window length must match WINDOW_FRAMES in vitis_part/IMU_capture/src/helloworld.c
--
-- capture       : rising edge starts a new window (holding it does not restart)
-- frame_complete: LEVEL, '1' = window finished and BRAM holds valid data.
--                 Cleared when the next window starts. (A level, not a pulse,
--                 so the CPU polling the AXI GPIO cannot miss it.)
----------------------------------------------------------------------------------

library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use IEEE.NUMERIC_STD.ALL;

entity BRAM_IMU_con2 is
    port (
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in std_logic_vector(15 downto 0);
        new_data   : in std_logic;
        capture    : in std_logic;
        addres_count : in std_logic_vector(3 downto 0);

        bram_dout  : out  std_logic_vector(31 downto 0);
        bram_addr  : out std_logic_vector(31 downto 0);
        bram_we    : out std_logic_vector(3 downto 0);
        bram_en    : out std_logic;
        frame_complete: out std_logic
    );
end BRAM_IMU_con2;

architecture Behavioral of BRAM_IMU_con2 is
    constant MAX_ADDR : unsigned(12 downto 0) := to_unsigned(2495, 13);  -- 416 frames (104 Hz * 4 s) * 6 axes - 1 (start at zero)
    signal addr_count : unsigned(12 downto 0) := (others => '0');
    signal active     : std_logic := '0';      -- currently writing the window
    signal armed      : std_logic := '0';      -- capture edge seen, waiting for frame boundary
    signal done       : std_logic := '0';      -- window finished, BRAM valid

    -- capture comes from a pin: synchronise it to clk, then edge-detect
    signal cap_s1, cap_s2, cap_prev : std_logic := '0';
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                addr_count <= (others => '0');
                active     <= '0';
                armed      <= '0';
                done       <= '0';
                cap_s1     <= '0';
                cap_s2     <= '0';
                cap_prev   <= '0';
                bram_we    <= "0000";
                bram_dout  <= (others => '0');
                bram_addr  <= (others => '0');
            else
                bram_we <= "0000";

                cap_s1   <= capture;
                cap_s2   <= cap_s1;
                cap_prev <= cap_s2;

                -- rising edge of capture: arm a new window (ignored while one is running)
                if cap_s2 = '1' and cap_prev = '0' and active = '0' then
                    armed <= '1';
                    done  <= '0';
                end if;

                -- start only on a frame boundary: CTRL is reading Gx_L (ROM index 1),
                -- so the next word from IMU_LH_combine is Gx -> word 0
                if armed = '1' and addres_count = "0001" then
                    armed      <= '0';
                    active     <= '1';
                    addr_count <= (others => '0');
                end if;

                if new_data = '1' and active = '1' then
                    bram_addr <= (31 downto 15 => '0') & std_logic_vector(addr_count) & "00";
                    bram_dout <= x"0000" & data_in;
                    bram_we   <= "1111";
                    if addr_count = MAX_ADDR then          -- last Az written: window complete
                        addr_count <= (others => '0');
                        active     <= '0';
                        done       <= '1';
                    else
                        addr_count <= addr_count + 1;
                    end if;
                end if;
            end if;
        end if;
    end process;

    frame_complete <= done;
    bram_en <= '1';
end Behavioral;
