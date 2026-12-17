library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity design_3_tb is
end design_3_tb;

architecture Behavioral of design_3_tb is

    signal clk  : std_logic := '0';
    signal en   : std_logic := '0';
    signal rst  : std_logic := '1';
    signal MISO : std_logic := '0';

    signal CS       : std_logic;
    signal SCLK     : std_logic;
    signal MOSI     : std_logic;

begin

    --------------------------------------------------------------------------
    -- 100 MHz clock
    --------------------------------------------------------------------------
    clk <= not clk after 8 ns;


    --------------------------------------------------------------------------
    -- DUT
    --------------------------------------------------------------------------
    DUT : entity work.design_3_wrapper
        port map (
            clk      => clk,
            en       => en,
            rst      => rst,
            MISO     => MISO,
            
            CS       => CS,
            SCLK     => SCLK,
            MOSI     => MOSI
        );


    --------------------------------------------------------------------------
    -- Stimulus
    --------------------------------------------------------------------------
    stimulus : process
    begin

        ----------------------------------------------------------------------
        -- Reset
        ----------------------------------------------------------------------
        rst <= '1';
        en  <= '0';
        MISO <= '0';

        wait for 100 ns;

        ----------------------------------------------------------------------
        -- Release reset
        ----------------------------------------------------------------------
        rst <= '0';

        wait for 100 ns;

        ----------------------------------------------------------------------
        -- Enable system
        ----------------------------------------------------------------------
        en <= '1';

        ----------------------------------------------------------------------
        -- Wait for SPI activity
        ----------------------------------------------------------------------
        wait for 1 us;

        ----------------------------------------------------------------------
        -- SPI MISO test data
        ----------------------------------------------------------------------
        -- We will replace this with a proper SPI slave model.
        MISO <= '0';

        wait for 10 us;

        MISO <= '1';

        wait for 10 us;

        MISO <= '0';

        wait for 10 us;

        MISO <= '1';

        wait for 10 us;

        MISO <= '0';

        wait for 10 us;

        MISO <= '1';

        wait for 10 us;

        MISO <= '0';

        wait for 10 us;

        MISO <= '1';

        wait;

    end process;

end Behavioral;