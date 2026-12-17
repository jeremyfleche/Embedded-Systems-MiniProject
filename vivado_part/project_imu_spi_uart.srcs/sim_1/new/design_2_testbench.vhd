library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity design_2_testbench is
end design_2_testbench;

architecture sim of design_2_testbench is

    signal tb_clk      : std_logic := '0';
    signal tb_rst      : std_logic := '1';
    signal tb_sin      : std_logic := '1';
    signal tb_sout     : std_logic;

begin

    -- 16x UART clock
    -- Change this period if your actual design uses another clock.
    tb_clk <= not tb_clk after 4 ns;

    -- Device under test
    uut : entity work.design_2_wrapper
        port map (
            clk      => tb_clk,
            rst      => tb_rst,
            sin      => tb_sin,
            sout     => tb_sout
        );

    -- Test stimulus
    process

        procedure uart_bit(b : std_logic) is
        begin
            tb_sin <= b;

            -- One UART bit = 16 clock cycles
            for i in 1 to 1085 loop
                wait until rising_edge(tb_clk);
            end loop;
        end procedure;

    begin

        -- Reset
        
        tb_sin <= '1';
        wait for 100 ns;

        

        -- UART idle
        wait for 100 ns;

        -- Send byte 0x55
        --
        -- UART sends LSB first:
        --
        -- 0x55 = 01010101
        -- transmitted: 1 0 1 0 1 0 1 0

        -- Start bit
        uart_bit('0');

        -- Data bits, LSB first
        uart_bit('1'); -- bit 0
        uart_bit('0'); -- bit 1
        uart_bit('1'); -- bit 2
        uart_bit('0'); -- bit 3
        uart_bit('1'); -- bit 4
        uart_bit('0'); -- bit 5
        uart_bit('1'); -- bit 6
        uart_bit('0'); -- bit 7

        -- Stop bit
        uart_bit('1');

        -- Back to idle
        tb_sin <= '1';

        wait for 1 us;
    end process;

end sim;