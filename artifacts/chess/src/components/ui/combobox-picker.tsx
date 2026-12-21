import * as React from 'react';
import { Check, ChevronDown } from 'lucide-react';
import { cn } from '@/lib/utils';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import {
  Command,
  CommandEmpty,
  CommandInput,
  CommandItem,
  CommandList,
} from '@/components/ui/command';

export interface ComboboxPickerItem {
  /** Unique value for the item (used for selection). */
  value: string;
  /** Text used for search matching. */
  searchText: string;
  /** Primary line rendered in the list and on the trigger. */
  label: React.ReactNode;
  /** Plain-text label for the closed trigger (falls back to label if it's a string). */
  triggerLabel?: string;
  /** Optional second line (e.g. metrics summary). */
  subtitle?: string;
  /** Optional data-testid for the item. */
  testId?: string;
}

interface ComboboxPickerProps {
  items: ComboboxPickerItem[];
  value: string | null | undefined;
  onValueChange: (value: string) => void;
  placeholder?: string;
  searchPlaceholder?: string;
  emptyText?: string;
  disabled?: boolean;
  id?: string;
  testId?: string;
  className?: string;
}

/**
 * A searchable, height-capped, scrollable picker built on Popover + Command.
 * Replaces Radix Select for long lists that would otherwise overflow the viewport.
 */
export function ComboboxPicker({
  items,
  value,
  onValueChange,
  placeholder = 'Select…',
  searchPlaceholder = 'Search…',
  emptyText = 'No matches.',
  disabled,
  id,
  testId,
  className,
}: ComboboxPickerProps) {
  const [open, setOpen] = React.useState(false);
  const selected = items.find((it) => it.value === value);
  const triggerText =
    selected?.triggerLabel ??
    (typeof selected?.label === 'string' ? selected.label : undefined) ??
    selected?.searchText;

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <button
          type="button"
          role="combobox"
          aria-expanded={open}
          id={id}
          data-testid={testId}
          disabled={disabled}
          className={cn(
            'flex h-9 w-full items-center justify-between whitespace-nowrap rounded-md border border-input bg-transparent px-3 py-2 text-sm shadow-sm ring-offset-background focus:outline-none focus:ring-1 focus:ring-ring disabled:cursor-not-allowed disabled:opacity-50',
            !selected && 'text-muted-foreground',
            className,
          )}
        >
          <span className="truncate text-left">{selected ? triggerText : placeholder}</span>
          <ChevronDown className="ml-2 h-4 w-4 shrink-0 opacity-50" />
        </button>
      </PopoverTrigger>
      <PopoverContent
        className="w-[var(--radix-popover-trigger-width)] max-w-[calc(100vw-1rem)] p-0"
        align="start"
        collisionPadding={8}
      >
        <Command>
          <CommandInput placeholder={searchPlaceholder} className="h-9" />
          <CommandList className="max-h-[min(300px,var(--radix-popover-content-available-height,300px))] overscroll-contain">
            <CommandEmpty>{emptyText}</CommandEmpty>
            {items.map((it) => (
              <CommandItem
                key={it.value}
                value={it.searchText}
                data-testid={it.testId}
                onSelect={() => {
                  onValueChange(it.value);
                  setOpen(false);
                }}
              >
                <span className="flex min-w-0 flex-1 flex-col">
                  <span className="flex items-center gap-1.5">{it.label}</span>
                  {it.subtitle && (
                    <span className="line-clamp-2 text-xs text-muted-foreground">{it.subtitle}</span>
                  )}
                </span>
                <Check
                  className={cn(
                    'ml-2 h-4 w-4 shrink-0',
                    it.value === value ? 'opacity-100' : 'opacity-0',
                  )}
                />
              </CommandItem>
            ))}
          </CommandList>
        </Command>
      </PopoverContent>
    </Popover>
  );
}
