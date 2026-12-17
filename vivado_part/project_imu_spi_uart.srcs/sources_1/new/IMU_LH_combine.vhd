----------------------------------------------------------------------------------
-- Company: 
-- Engineer: 
-- 
-- Create Date: 11/15/2026 08:29:47 PM
-- Design Name: 
-- Module Name: IMU_LH_combine - Behavioral
-- Project Name: 
-- Target Devices: 
-- Tool Versions: 
-- Description: 
-- 
-- Dependencies: 
-- 
-- Revision:
-- Revision 0.01 - File Created
-- Additional Comments:
-- 
----------------------------------------------------------------------------------


library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

-- Uncomment the following library declaration if using
-- arithmetic functions with Signed or Unsigned values
use IEEE.NUMERIC_STD.ALL;

-- Uncomment the following library declaration if instantiating
-- any Xilinx leaf cells in this code.
--library UNISIM;
--use UNISIM.VComponents.all;

entity IMU_LH_combine is
  Port ( 
        clk        : in  std_logic;
        rst        : in  std_logic;
        data_in    : in std_logic_vector(7 downto 0);
        new_data   : in std_logic;

        data_dout  : out  std_logic_vector(15 downto 0);
        data_finished  : out std_logic
  );
end IMU_LH_combine;

architecture Behavioral of IMU_LH_combine is
    signal word_count : std_logic := '0';
    signal first_byte : std_logic_vector(7 downto 0) := (others => '0');

begin

    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then
                word_count <= '0';
                first_byte <= (others => '0');

                data_finished   <= '0';
                data_dout <= (others => '0');

            else

                data_finished <= '0';

                if new_data = '1' then
                    if word_count = '0' then
                        -- First byte
                        first_byte <= data_in;
                        word_count <= '1';

                    else
                        -- Second byte
                        data_dout <= data_in & first_byte;
                        data_finished   <= '1';

                        word_count <= '0';
                    end if;

                end if;
            end if;
        end if;
    end process;
    
end Behavioral;
